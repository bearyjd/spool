"""Alerts reach the terminal, the desktop and the speaker without ever waiting.

Every program is a spy: nothing is notified or played.
"""

import io
import subprocess
import threading
import time

import pytest

from spool import alerts
from spool.alerts import Alerter, required_programs, spawn_detached
from spool.notice import Notice

NOTICE = Notice("disk_low", 754.9, "-the disk is running out")
NOTIFY = [
    "notify-send", "--app-name=spool", "--urgency=critical", "--",
    "Spool", "-the disk is running out",
]  # fmt: skip
SOUND = ["canberra-gtk-play", "--id=dialog-warning"]
PROMPTLY_S = 2.0  # far above the wait for output, far below a hung write


class Broken(io.StringIO):
    def write(self, text: str) -> int:
        raise BrokenPipeError("the terminal is gone")


class Paused(io.StringIO):
    """A terminal that takes nothing until it is released."""

    def __init__(self) -> None:
        super().__init__()
        self.released = threading.Event()
        self.writes = 0

    def write(self, text: str) -> int:
        self.writes += 1
        self.released.wait(PROMPTLY_S * 2)
        self.released.set()  # a caller that did wait fails the test, not hangs it
        return super().write(text)


def test_alert_is_printed_and_dispatched():
    out, started = io.StringIO(), []

    Alerter(out, started.append, in_container=False)(NOTICE)

    assert out.getvalue() == "ALERT 0:12:34  -the disk is running out\n"
    assert started == [NOTIFY, SOUND]


def test_programs_run_on_the_host_from_a_container():
    started = []

    Alerter(io.StringIO(), started.append, in_container=True)(NOTICE)

    host = "distrobox-host-exec"
    assert started == [[host, *NOTIFY], [host, *SOUND]]


@pytest.mark.parametrize("error", [FileNotFoundError("absent"), ValueError("null")])
def test_alert_never_raises_when_programs_cannot_start(error):
    out, tried = io.StringIO(), []

    def spawn(argv):
        tried.append(argv)
        raise error

    Alerter(out, spawn, in_container=False)(NOTICE)

    assert tried == [NOTIFY, SOUND]  # one failure does not stop the other
    printed = out.getvalue()
    assert "-the disk is running out" in printed
    assert f"could not start notify-send: {error}" in printed
    assert f"could not start canberra-gtk-play: {error}" in printed


def test_a_failure_names_the_program_not_the_container_wrapper():
    out = io.StringIO()

    def spawn(argv):
        raise OSError("absent")

    Alerter(out, spawn, in_container=True)(NOTICE)

    assert "could not start notify-send: absent" in out.getvalue()


def _closed() -> io.StringIO:
    out = io.StringIO()
    out.close()
    return out


@pytest.mark.parametrize("out", [Broken(), _closed()], ids=["broken", "closed"])
def test_alert_never_raises_when_the_terminal_is_gone(out, caplog):
    started = []

    Alerter(out, started.append, in_container=False)(NOTICE)

    assert started == [NOTIFY, SOUND]
    assert "could not be printed" in caplog.text


def test_alert_never_blocks_on_a_paused_terminal():
    out, started = Paused(), []
    alert = Alerter(out, started.append, in_container=False)

    began = time.monotonic()
    for _ in range(50):
        alert(NOTICE)
    took = time.monotonic() - began

    try:
        assert took < PROMPTLY_S
        assert started == [NOTIFY, SOUND] * 50  # still notified and sounded
        assert out.writes == 1  # no thread piles up behind the stuck one
    finally:
        out.released.set()


def test_printing_resumes_when_the_terminal_does():
    out = Paused()
    alert = Alerter(out, lambda argv: None, in_container=False)
    before = set(threading.enumerate())
    alert(NOTICE)
    out.released.set()
    for thread in set(threading.enumerate()) - before:
        thread.join(PROMPTLY_S)

    alert(Notice("resumed", 3600.0, "capture resumed"))

    assert out.getvalue().endswith("ALERT 1:00:00  capture resumed\n")


def test_alert_never_raises_when_no_thread_can_start(monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    started = []
    monkeypatch.setattr(threading.Thread, "start", refuse)

    Alerter(io.StringIO(), started.append, in_container=False)(NOTICE)

    assert started == [NOTIFY, SOUND]


class SpyProcess:
    """Stands in for ``Popen``; its ``wait`` returns only when released."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.waiting = threading.Event()
        self.released = threading.Event()

    def __call__(self, argv, **options):
        self.calls.append((argv, options))
        return self

    def wait(self) -> int:
        self.waiting.set()
        self.released.wait(30)
        return 0


def test_spawned_alerts_are_detached_and_reaped_without_waiting(monkeypatch):
    spy = SpyProcess()
    monkeypatch.setattr(alerts.subprocess, "Popen", spy)

    began = time.monotonic()
    spawn_detached(SOUND)

    try:
        assert time.monotonic() - began < PROMPTLY_S
        assert spy.waiting.wait(PROMPTLY_S)  # reaped in the background
        assert spy.calls == [
            (
                SOUND,
                {
                    "stdin": subprocess.DEVNULL,
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.DEVNULL,
                    "start_new_session": True,  # outlives Ctrl-C and hang-up
                },
            )
        ]
    finally:
        spy.released.set()


def test_required_programs():
    assert required_programs(False) == ("notify-send", "canberra-gtk-play")
    assert required_programs(True) == ("distrobox-host-exec",)
