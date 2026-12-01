"""Keep-awake holds an inhibitor for the length of a take and releases it.

No test inhibits sleep: the inhibitor is a spy, or a harmless Python child.
"""

import io
import logging
import os
import subprocess
import sys
import threading
import time

import pytest

from spool import awake
from spool.awake import (
    AwakeError,
    host_programs,
    inhibit_command,
    keep_awake,
    required_programs,
)

INHIBIT = [
    "systemd-inhibit", "--what=sleep:idle:handle-lid-switch", "--who=spool",
    "--why=recording", "cat",
]  # fmt: skip
# Reads its input to the end, as cat does.
WAITS = [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]
FAILS = [sys.executable, "-c", "import sys; sys.exit('Access denied')"]
PROMPTLY_S = 2.0


class FakeInhibitor:
    """A child that ends when its input closes, unless it ignores that."""

    def __init__(self, exit_code: int | None = None, deaf: bool = False) -> None:
        self.returncode = exit_code
        self.deaf = deaf
        self.stdin = io.BytesIO()
        self.stderr = None
        self.killed = False
        self.calls: list[tuple] = []
        self.waits: list[float] = []

    def __call__(self, command, **options):
        self.calls.append((command, options))
        return self

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float) -> int:
        self.waits.append(timeout)
        if self.returncode is None and self.stdin.closed and not self.deaf:
            self.returncode = 0
        if self.returncode is None:
            raise subprocess.TimeoutExpired("inhibitor", timeout)
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class Recording:
    """``Popen`` as it is, keeping the children it started."""

    def __init__(self) -> None:
        self.children: list[subprocess.Popen] = []

    def __call__(self, command, **options):
        self.children.append(subprocess.Popen(command, **options))
        return self.children[-1]


def test_inhibit_command():
    assert inhibit_command(False) == INHIBIT
    assert inhibit_command(True) == ["distrobox-host-exec", *INHIBIT]


def test_host_programs():
    assert host_programs(False) == ()
    assert host_programs(True) == ("systemd-inhibit",)


def test_required_programs():
    assert required_programs(False) == ("systemd-inhibit",)
    assert required_programs(True) == ("distrobox-host-exec",)


def test_inhibitor_is_started_detached_and_given_time_to_fail():
    child = FakeInhibitor()

    with keep_awake(INHIBIT, spawn=child, settle_s=0.7):
        assert child.waits == [0.7]
        assert not child.stdin.closed

    assert child.calls == [
        (
            INHIBIT,
            {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.PIPE,
                "start_new_session": True,
            },
        )
    ]


def test_inhibit_released_on_exit():
    child = FakeInhibitor()

    with keep_awake(INHIBIT, spawn=child):
        pass

    assert child.stdin.closed
    assert child.returncode == 0
    assert not child.killed


def test_inhibit_released_when_the_take_raises():
    child = FakeInhibitor()

    with pytest.raises(KeyboardInterrupt), keep_awake(INHIBIT, spawn=child):
        raise KeyboardInterrupt

    assert child.stdin.closed
    assert child.returncode == 0


def test_inhibit_released_when_interrupted_while_settling():
    class Interrupted(FakeInhibitor):
        def wait(self, timeout: float) -> int:
            if not self.waits:
                self.waits.append(timeout)
                raise KeyboardInterrupt
            return super().wait(timeout)

    child = Interrupted()

    with pytest.raises(KeyboardInterrupt), keep_awake(INHIBIT, spawn=child):
        pytest.fail("the block must not run")

    assert child.stdin.closed
    assert child.returncode == 0


def test_inhibit_that_exits_early_is_an_error():
    child = FakeInhibitor(exit_code=1)

    with (
        pytest.raises(AwakeError, match="exit status 1"),
        keep_awake(INHIBIT, spawn=child),
    ):
        pytest.fail("the block must not run")

    assert child.stdin.closed


@pytest.mark.parametrize("error", [FileNotFoundError("absent"), ValueError("null")])
def test_inhibit_that_cannot_start_is_an_error(error):
    def spawn(command, **options):
        raise error

    with (
        pytest.raises(AwakeError, match=f"could not be started: {error}"),
        keep_awake(INHIBIT, spawn=spawn),
    ):
        pytest.fail("the block must not run")


def test_inhibitor_that_does_not_end_is_killed(caplog):
    child = FakeInhibitor(deaf=True)

    with keep_awake(INHIBIT, spawn=child):
        pass

    assert child.killed
    assert child.waits[1:] == [awake.RELEASE_S, awake.RELEASE_S]
    assert "did not end" in caplog.text


def test_inhibitor_that_survives_the_kill_does_not_hang_the_exit(caplog):
    class Unkillable(FakeInhibitor):
        def kill(self) -> None:
            self.killed = True

    with keep_awake(INHIBIT, spawn=Unkillable(deaf=True)):
        pass

    assert "still running" in caplog.text


@pytest.mark.parametrize(
    ("said", "reason"), [(b"", ""), (b"Access denied\n", ": Access denied")]
)
def test_a_pipe_left_open_does_not_delay_the_error(said, reason):
    read_end, write_end = os.pipe()
    os.write(write_end, said)
    # Closed late, so a read that waited for the end would show up as slow.
    holder = threading.Timer(PROMPTLY_S * 2, os.close, [write_end])
    holder.start()
    child = FakeInhibitor(exit_code=1)
    child.stderr = os.fdopen(read_end, "rb")

    began = time.monotonic()
    with pytest.raises(AwakeError) as caught, keep_awake(INHIBIT, spawn=child):
        pytest.fail("the block must not run")
    took = time.monotonic() - began

    holder.cancel()
    holder.join()
    if took < PROMPTLY_S:
        os.close(write_end)  # the timer was cancelled before it could
    assert took < PROMPTLY_S
    assert str(caught.value).endswith(f"(exit status 1){reason}")


def test_inhibitor_lost_during_the_take_is_logged(caplog):
    child = FakeInhibitor()

    with keep_awake(INHIBIT, spawn=child):
        child.returncode = 3

    assert "ended before the recording did (exit status 3)" in caplog.text


def test_nothing_is_logged_when_all_goes_well(caplog):
    caplog.set_level(logging.DEBUG, logger="spool.awake")

    with keep_awake(INHIBIT, spawn=FakeInhibitor()):
        pass

    assert caplog.records == []


def test_a_real_child_lives_for_the_block_in_its_own_session():
    spawn = Recording()

    with keep_awake(WAITS, spawn=spawn, settle_s=0.05):
        (child,) = spawn.children
        assert child.poll() is None
        assert os.getsid(child.pid) == child.pid

    assert child.returncode == 0  # ended by the closed input, not by a signal
    assert child.stderr.closed


def test_a_real_child_that_fails_says_why():
    with (
        pytest.raises(AwakeError, match="exit status 1.*Access denied"),
        keep_awake(FAILS, settle_s=30),
    ):
        pytest.fail("the block must not run")
