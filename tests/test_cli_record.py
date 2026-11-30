"""``spool record`` as the command line starts it, and its real surroundings.

No test here records from anything real: the real surroundings are only built.
"""

import io
import logging
import os
import sys

import pytest

from spool import awake, cli, record_cmd
from spool.alerts import Alerter
from spool.audio import make_backend
from spool.audio.base import SourceError
from spool.limits import Limits
from spool.settings import Settings
from spool.terminal import StopSignals


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A temp library; HOME is moved so no real configuration is read."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SPOOL_LIBRARY", str(tmp_path / "tapes"))
    return tmp_path / "tapes"


@pytest.fixture
def root_handlers():
    """Take back what a command adds to the root logger."""
    root = logging.getLogger()
    before = list(root.handlers)
    yield
    for handler in set(root.handlers) - set(before):
        root.removeHandler(handler)


def test_there_is_no_backend_yet(tmp_path):
    with pytest.raises(SourceError, match="no capture backend yet"):
        make_backend(Settings(tmp_path))


def test_record_says_there_is_no_backend(library, capsys):
    assert cli.main(["record", "002"]) == 1
    assert "error: no capture backend yet" in capsys.readouterr().err
    assert not library.exists()


@pytest.mark.parametrize("status", [0, 2, 130])
def test_record_is_given_the_backend_and_the_terminal(
    library, monkeypatch, root_handlers, status
):
    backend, surroundings, seen = object(), object(), []
    stdin = type("Stdin", (), {"fileno": lambda self: 7})()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(cli, "make_backend", lambda settings: backend)
    monkeypatch.setattr(cli, "detect_container", lambda: True)
    monkeypatch.setattr(
        cli, "terminal_io", lambda *args: seen.append(args) or surroundings
    )
    monkeypatch.setattr(cli, "record_tape", lambda *args: seen.append(args) or status)

    assert cli.main(["record", "002"]) == status

    built, recorded = seen
    assert built == (7, sys.stdout, True)
    assert recorded == ("002", Settings(library), backend, surroundings, Limits())
    # A thread that logs after the command must not fall back to stderr.
    handlers = logging.getLogger().handlers
    assert any(isinstance(h, logging.NullHandler) for h in handlers)


@pytest.mark.parametrize("contained", [False, True])
def test_terminal_io_wires_the_real_parts(tmp_path, contained):
    read_end, write_end = os.pipe()
    out = io.StringIO()
    try:
        surroundings = record_cmd.terminal_io(read_end, out, contained)
        os.write(write_end, b"yes\n")
        assert surroundings.ask("go?") == "yes"
        os.write(write_end, b"\n")
        assert surroundings.watch_enter()() is True
    finally:
        os.close(read_end)
        os.close(write_end)
    assert out.getvalue() == "go? "
    assert surroundings.in_container is contained and surroundings.out is out
    assert isinstance(surroundings.alerter, Alerter)  # built, never called
    assert surroundings.keep_awake.func is awake.keep_awake  # nor this
    assert surroundings.keep_awake.args == (awake.inhibit_command(contained),)
    assert surroundings.free_bytes(tmp_path) > 0
    assert surroundings.calibration_window_s == 15.0
    with surroundings.signals() as stop:
        assert isinstance(stop, StopSignals) and stop.requested() is None


def test_a_signal_cancels_the_real_prompt():
    read_end, write_end = os.pipe()
    try:
        surroundings = record_cmd.terminal_io(read_end, io.StringIO(), False)
        with surroundings.signals() as stop:
            stop.note(2)
            with pytest.raises(record_cmd.Cancelled):
                surroundings.ask("go?")
    finally:
        os.close(read_end)
        os.close(write_end)


def test_a_container_is_recognised_by_its_marker(tmp_path):
    marker = tmp_path / ".containerenv"
    markers = (str(tmp_path / "absent"), str(marker))
    assert record_cmd.detect_container(markers) is False
    marker.touch()
    assert record_cmd.detect_container(markers) is True
