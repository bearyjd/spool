"""What must hold before a take: the programs, the player and the disk space.

It takes no mixer, so it cannot change the volume.
"""

import math
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from spool.audio.base import Identity, Player, PlayerBusy, SourceError
from spool.awake import HOST_EXEC, on_host
from spool.faults import MIB, READ_TIMEOUT_S, busy, close_stream
from spool.limits import BYTES_PER_FRAME, RATE, Limits

HOST_CHECK_TIMEOUT_S = 5.0
# Succeeds if its argument is a program. The name is never part of the script.
HOST_LOOKUP = ("sh", "-c", 'command -v "$1"', "sh")


class PreflightError(Exception):
    """A take cannot start; ``problems`` names everything that stops it."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def preflight(
    player: Player,
    free_bytes: Callable[[Path], int],
    destination: Path,
    cap_s: float,
    required: Sequence[str],
    limits: Limits,
    now: Callable[[], float],
    which: Callable[[str], str | None] = shutil.which,
    host_required: Sequence[str] = (),
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Identity:
    """The player to record from, or PreflightError with every problem found.

    The disk space is checked where ``destination``, a folder the take is to be
    written in or under, is. ``host_required`` names the programs needed on the
    host of a container.
    """
    problems = _check_programs(required, host_required, which, run)
    identity, player_problem = _check_player(player, limits, now)
    disk_problem = _check_disk(free_bytes, destination, cap_s, limits)
    problems += [found for found in (player_problem, disk_problem) if found]
    if problems:
        raise PreflightError(problems)
    return identity


def _check_programs(
    required: Sequence[str],
    host_required: Sequence[str],
    which: Callable[[str], str | None],
    run: Callable[..., subprocess.CompletedProcess],
) -> list[str]:
    """What is wrong with the programs, here and on the host."""
    wrapper = (HOST_EXEC,) if host_required else ()
    local = dict.fromkeys((*required, *wrapper))  # each is named once
    missing = [name for name in local if which(name) is None]
    problems = [f"the program {name} was not found" for name in missing]
    if HOST_EXEC not in missing:  # without it the host cannot be asked
        checks = (_check_on_host(name, run) for name in host_required)
        problems += [found for found in checks if found]
    return problems


def _check_on_host(
    name: str, run: Callable[..., subprocess.CompletedProcess]
) -> str | None:
    """What is wrong with the host program ``name``, if anything."""
    try:
        status = run(
            on_host((*HOST_LOOKUP, name), in_container=True),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=HOST_CHECK_TIMEOUT_S,
            check=False,
        ).returncode
    except subprocess.TimeoutExpired:
        reason = f"no answer within {HOST_CHECK_TIMEOUT_S:g} s"
    except (OSError, ValueError) as error:
        reason = str(error)
    else:
        if status == 0:
            return None
        return (
            f"the program {name} was not found on the host (check exit status {status})"
        )
    return f"could not check for the program {name} on the host: {reason}"


def _check_player(
    player: Player, limits: Limits, now: Callable[[], float]
) -> tuple[Identity | None, str | None]:
    """The player if it delivers audio, else what is wrong with it."""
    try:
        identity = player.find()
        if identity is None:
            return None, "the player was not found, or more than one matches"
        if not _delivers(player, identity, limits.stall_s, now):
            silence = f"the player delivered no audio within {limits.stall_s:g} s"
            return None, silence
    except PlayerBusy as error:
        return None, busy(error).message
    except (SourceError, OSError) as error:
        return None, f"the player could not be read: {error}"
    return identity, None


def _delivers(
    player: Player, identity: Identity, within_s: float, now: Callable[[], float]
) -> bool:
    """Whether any audio arrives in time. What does arrive is discarded."""
    stream = player.open(identity)
    try:
        deadline = now() + within_s
        while not stream.read(READ_TIMEOUT_S):
            if now() >= deadline:
                return False
        return True
    finally:
        close_stream(stream)


def _check_disk(
    free_bytes: Callable[[Path], int], destination: Path, cap_s: float, limits: Limits
) -> str | None:
    """Room for the longest take, waiting for play included, and a margin."""
    frames = math.ceil((limits.startup_s + cap_s) * RATE)
    needed = frames * BYTES_PER_FRAME + limits.disk_margin_bytes
    try:
        free = free_bytes(destination)
    except OSError as error:
        return f"the free space in {destination} could not be checked: {error}"
    if free >= needed:
        return None
    return (
        f"not enough disk space in {destination}: "
        f"{math.ceil(needed / MIB)} MiB needed, {free // MIB} MiB free"
    )
