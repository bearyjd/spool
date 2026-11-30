"""Alerts reach the terminal, the desktop and the speaker without ever waiting.

Every program is a spy: nothing is notified or played.
"""

import contextlib
import io
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from spool import alerts
from spool.alerts import (
    Alerter,
    host_programs,
    required_programs,
    spawn_detached,
)
from spool.notice import Notice

NOTICE = Notice("disk_low", 754.9, "-the disk is running out")
NOTIFY = [
    "notify-send", "--app-name=spool", "--urgency=critical", "--",
    "Spool", "-the disk is running out",
]  # fmt: skip
SOUND = ["canberra-gtk-play", "--id=dialog-warning"]
PROMPTLY_S = 2.0  # far above the wait for output, far below a hung write
SOURCES = Path(alerts.__file__).parents[1]
# Alerts a standard output nobody reads, then ends. Its spawn starts nothing.
UNREAD = """
import sys

from spool.alerts import Alerter
from spool.notice import Notice

alert = Alerter(sys.stdout, lambda argv: None, in_container=False)
alert(Notice("disk_low", 1.0, "x" * 1_000_000))
"""
# Alerts that output while it holds a partial line, says the call returned, and
# ends without the exit flush, which would wait on the full pipe.
BUFFERED = """
import os
import sys

from spool.alerts import Alerter
from spool.notice import Notice

alert = Alerter(sys.stdout, lambda argv: None, in_container=False)
sys.stdout.write("progress ")
alert(Notice("disk_low", 1.0, "the disk is running out"))
os.write(2, b"returned")
os._exit(0)
"""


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


def _join_new_threads(before: set[threading.Thread]) -> None:
    for thread in set(threading.enumerate()) - before:
        thread.join(PROMPTLY_S)


def test_printing_resumes_when_the_terminal_does():
    out = Paused()
    alert = Alerter(out, lambda argv: None, in_container=False)
    before = set(threading.enumerate())
    alert(NOTICE)
    out.released.set()
    _join_new_threads(before)

    alert(Notice("resumed", 3600.0, "capture resumed"))

    assert out.getvalue().endswith("ALERT 1:00:00  capture resumed\n")


def test_a_stuck_write_does_not_change_how_the_program_ends():
    unread, write_end = os.pipe()  # kept open, so the write stays stuck
    try:
        child = subprocess.run(
            [sys.executable, "-c", UNREAD],
            stdout=write_end,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(SOURCES)},
            timeout=30,
            check=False,
        )
    finally:
        os.close(write_end)
        os.close(unread)

    assert child.returncode == 0, child.stderr.decode(errors="replace")


def _fill(fd: int) -> None:
    """Leave no room in the pipe, so the next blocking write to it waits."""
    os.set_blocking(fd, False)
    for size in (65536, 1):
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(fd, b"x" * size)
    os.set_blocking(fd, True)  # the child shares this setting


def test_alert_returns_with_buffered_output_and_a_full_pipe():
    env = {**os.environ, "PYTHONPATH": str(SOURCES)}
    env.pop("PYTHONUNBUFFERED", None)  # the partial line has to stay buffered
    unread, write_end = os.pipe()  # kept open and never read
    try:
        _fill(write_end)
        child = subprocess.run(
            [sys.executable, "-c", BUFFERED],
            stdout=write_end,
            stderr=subprocess.PIPE,
            env=env,
            timeout=10,
            check=False,
        )
    finally:
        os.close(write_end)
        os.close(unread)

    assert child.returncode == 0, child.stderr.decode(errors="replace")
    assert child.stderr == b"returned"


def test_alert_to_a_file_is_written_whole_ahead_of_buffered_output(
    tmp_path, monkeypatch
):
    write = os.write
    monkeypatch.setattr(alerts.os, "write", lambda fd, data: write(fd, data[:5]))
    path = tmp_path / "terminal"

    with path.open("w", encoding="ascii") as out:
        out.write("before\n")  # still in the stream's buffer
        before = set(threading.enumerate())
        Alerter(out, lambda argv: None, False)(Notice("resumed", 1.0, "caf\u00e9"))
        _join_new_threads(before)

    # The stream is not flushed for an alert, and nothing in it is lost.
    assert path.read_text() == "ALERT 0:00:01  caf?\nbefore\n"


def test_alert_never_raises_when_the_pipe_is_broken(caplog):
    read_end, write_end = os.pipe()
    os.close(read_end)
    out = open(write_end, "w")  # noqa: SIM115 - closing it fails, see below
    out.write("never read")
    started, before = [], set(threading.enumerate())

    try:
        Alerter(out, started.append, in_container=False)(NOTICE)
        _join_new_threads(before)
    finally:
        with contextlib.suppress(BrokenPipeError):
            out.close()

    assert started == [NOTIFY, SOUND]
    assert "could not be printed" in caplog.text


def test_alert_never_raises_when_no_thread_can_start(monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    started = []
    monkeypatch.setattr(threading.Thread, "start", refuse)

    Alerter(io.StringIO(), started.append, in_container=False)(NOTICE)

    assert started == [NOTIFY, SOUND]


class SpyProcess:
    """Stands in for ``Popen``; its ``wait`` returns only when released."""

    def __init__(self, status: int = 0) -> None:
        self.status = status
        self.calls: list[tuple] = []
        self.waiting = threading.Event()
        self.released = threading.Event()

    def __call__(self, argv, **options):
        self.calls.append((argv, options))
        return self

    def wait(self) -> int:
        self.waiting.set()
        self.released.wait(30)
        return self.status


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


@pytest.mark.parametrize("argv", [SOUND, ["distrobox-host-exec", *SOUND]])
@pytest.mark.parametrize("status", [1, 127, -9])
def test_a_failed_alert_program_is_logged_by_name(argv, status, monkeypatch, caplog):
    _reap_one(argv, status, monkeypatch)

    assert caplog.record_tuples == [
        (
            "spool.alerts",
            logging.WARNING,
            f"the alert program canberra-gtk-play failed (exit status {status})",
        )
    ]


def test_a_successful_alert_program_is_not_logged(monkeypatch, caplog):
    _reap_one(SOUND, 0, monkeypatch)

    assert caplog.record_tuples == []


def _reap_one(argv, status, monkeypatch) -> None:
    """Spawn a spy that ends with ``status`` and wait until it is reaped."""
    spy = SpyProcess(status)
    spy.released.set()
    monkeypatch.setattr(alerts.subprocess, "Popen", spy)
    before = set(threading.enumerate())

    spawn_detached(argv)

    _join_new_threads(before)
    assert spy.waiting.is_set()


def test_required_programs():
    assert required_programs(False) == ("notify-send", "canberra-gtk-play")
    assert required_programs(True) == ("distrobox-host-exec",)


def test_host_programs():
    assert host_programs(False) == ()
    assert host_programs(True) == ("notify-send", "canberra-gtk-play")
