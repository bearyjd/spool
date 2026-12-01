"""Keeping the computer awake while a take is recorded.

An inhibitor program holds the lock for as long as its input stays open, so the
lock is also released if Spool dies.
"""

import contextlib
import logging
import os
import subprocess
from collections.abc import Callable, Iterator, Sequence
from typing import IO

# Runs a program on the host from inside a container.
HOST_EXEC = "distrobox-host-exec"
INHIBITOR = "systemd-inhibit"
INHIBIT = (
    INHIBITOR,
    "--what=sleep:idle:handle-lid-switch",
    "--who=spool",
    "--why=recording",
    "cat",  # ends, and so releases the lock, when its input closes
)
SETTLE_S = 1.0  # an inhibitor that is going to fail has done so by then
RELEASE_S = 5.0  # how long a released inhibitor has to end
REASON_BYTES = 2000  # of what a failed inhibitor said

logger = logging.getLogger(__name__)


class AwakeError(Exception):
    """The computer cannot be kept awake."""


def on_host(argv: Sequence[str], in_container: bool) -> list[str]:
    """The command that runs ``argv`` on the host."""
    return [HOST_EXEC, *argv] if in_container else list(argv)


def inhibit_command(in_container: bool) -> list[str]:
    return on_host(INHIBIT, in_container)


def required_programs(in_container: bool) -> tuple[str, ...]:
    """The local programs keep-awake needs. See ``host_programs`` for the rest."""
    return (HOST_EXEC,) if in_container else (INHIBITOR,)


def host_programs(in_container: bool) -> tuple[str, ...]:
    """The programs keep-awake needs on the host of a container."""
    return (INHIBITOR,) if in_container else ()


@contextlib.contextmanager
def keep_awake(
    command: Sequence[str],
    spawn: Callable[..., subprocess.Popen] = subprocess.Popen,
    settle_s: float = SETTLE_S,
) -> Iterator[None]:
    """Hold ``command`` running for the block.

    Raises AwakeError, without entering the block, if it cannot be started or
    ends within ``settle_s``.
    """
    try:
        process = spawn(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,  # Ctrl-C or hang-up must not release it
        )
    except (OSError, ValueError) as error:
        raise AwakeError(
            f"the sleep inhibitor could not be started: {error}"
        ) from error
    try:
        _settle(process, settle_s)
        try:
            yield
        finally:
            if (status := process.poll()) is not None:
                logger.warning(
                    "the sleep inhibitor ended before the recording did "
                    "(exit status %s)",
                    status,
                )
    finally:
        _release(process)


def _settle(process: subprocess.Popen, settle_s: float) -> None:
    try:
        status = process.wait(timeout=settle_s)
    except subprocess.TimeoutExpired:
        return  # still running, so it holds the lock
    raise AwakeError(
        f"the sleep inhibitor ended at once (exit status {status})"
        f"{_reason(process.stderr)}"
    )


def _reason(stderr: IO[bytes] | None) -> str:
    """What the ended inhibitor said, without waiting for more."""
    if stderr is None:
        return ""
    # Something it started may still hold the pipe open.
    os.set_blocking(stderr.fileno(), False)
    said = (stderr.read(REASON_BYTES) or b"").decode(errors="replace").strip()
    return f": {said}" if said else ""


def _release(process: subprocess.Popen) -> None:
    """Close the inhibitor's input, and kill it only if that does not end it."""
    with contextlib.suppress(OSError):  # it may be gone already
        process.stdin.close()
    try:
        process.wait(timeout=RELEASE_S)
    except subprocess.TimeoutExpired:
        logger.warning("the sleep inhibitor did not end; killing it")
        process.kill()
        try:
            process.wait(timeout=RELEASE_S)
        except subprocess.TimeoutExpired:
            logger.warning("the sleep inhibitor is still running")
    finally:
        if process.stderr is not None:
            process.stderr.close()
