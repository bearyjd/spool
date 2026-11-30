"""Terminal output that never waits, keyboard input and stop signals."""

import fcntl
import io
import os
import signal
import threading
import time

import pytest

from spool.terminal import (
    Cancelled,
    Keyboard,
    StopSignals,
    Terminal,
    catch_stop_signals,
)

STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class Unexpected(Exception):
    """A signal reached the test with nothing of Spool's to catch it."""


def _unexpected(signum, frame):
    raise Unexpected(signum)


@pytest.fixture(autouse=True)
def fallback_handlers():
    """A signal that Spool does not catch must fail the test, not end pytest."""
    before = {number: signal.signal(number, _unexpected) for number in STOP_SIGNALS}
    yield
    for number, handler in before.items():
        signal.signal(number, handler)


@pytest.fixture
def pipe():
    read_end, write_end = os.pipe()
    ends = {"read": read_end, "write": write_end}
    yield ends
    for end in ends.values():
        if end is not None:
            os.close(end)


def close(pipe, name):
    os.close(pipe[name])
    pipe[name] = None


def fill(descriptor):
    """Fill a pipe, so that the next write to it blocks."""
    flags = fcntl.fcntl(descriptor, fcntl.F_GETFL)
    fcntl.fcntl(descriptor, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    try:
        while True:
            os.write(descriptor, b"x" * 4096)
    except BlockingIOError:
        pass
    finally:
        fcntl.fcntl(descriptor, fcntl.F_SETFL, flags)


def test_lines_and_prompts_are_written_in_order():
    out = io.StringIO()
    terminal = Terminal(out)
    terminal.line("one")
    terminal.prompt("two?")
    assert out.getvalue() == "one\ntwo? "


def test_progress_rewrites_one_line_and_is_ended_before_a_line():
    out = io.StringIO()
    terminal = Terminal(out)
    terminal.progress("first")
    terminal.line("after")
    terminal.progress("second")
    terminal.end_progress()
    terminal.end_progress()  # nothing is left to end
    terminal.line("last")
    assert out.getvalue() == "\r\x1b[Kfirst\nafter\n\r\x1b[Ksecond\nlast\n"


def test_a_real_file_is_written_below_its_stream(pipe):
    with open(pipe["write"], "w", closefd=False) as out:
        Terminal(out).line("héllo")
        # Nothing is left in the stream's buffer: the bytes are already there.
        assert os.read(pipe["read"], 100) == "héllo\n".encode()


def test_a_paused_terminal_never_blocks(pipe):
    fill(pipe["write"])
    before = threading.active_count()
    with open(pipe["write"], "w", closefd=False) as out:
        terminal = Terminal(out)
        started = time.monotonic()
        for _ in range(5):
            terminal.progress("level")
        terminal.line("one")
        terminal.line("two")
        assert time.monotonic() - started < 2.0
        # One write is stuck; the others were dropped, not piled up behind it.
        assert threading.active_count() == before + 1
        close(pipe, "read")  # the stuck write fails and its thread ends
        # Waited for: what it logs as it fails must not reach a later test.
        while threading.active_count() > before and time.monotonic() - started < 5:
            time.sleep(0.01)
        assert threading.active_count() == before


class _Gone(io.StringIO):
    def write(self, text):
        raise BrokenPipeError("the terminal is gone")


def test_a_closed_terminal_never_raises_and_is_logged_once(caplog):
    terminal = Terminal(_Gone())
    terminal.line("one")
    terminal.progress("two")
    terminal.prompt("three")
    assert len(caplog.records) == 1


def test_no_writer_thread_drops_the_line(monkeypatch):
    def refuse(thread):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    out = io.StringIO()
    Terminal(out).line("one")
    assert out.getvalue() == ""


def test_the_first_signal_says_how_to_stop():
    stop = StopSignals()
    assert stop.requested() is None
    stop.check()
    stop.note(signal.SIGINT, None)
    stop.note(signal.SIGTERM, None)
    assert stop.requested() == "owner"
    with pytest.raises(Cancelled):
        stop.check()


@pytest.mark.parametrize(
    ("number", "reason"),
    [
        (signal.SIGINT, "owner"),
        (signal.SIGTERM, "terminated"),
        (signal.SIGHUP, "terminated"),
    ],
)
def test_signals_only_set_a_flag_and_handlers_are_restored(number, reason):
    stop = StopSignals()
    with catch_stop_signals(stop):
        os.kill(os.getpid(), number)  # this test process, nothing else
        os.kill(os.getpid(), number)
        assert stop.requested() == reason
    assert all(signal.getsignal(n) is _unexpected for n in STOP_SIGNALS)


def test_handlers_are_restored_after_an_error():
    with pytest.raises(KeyError), catch_stop_signals(StopSignals()):
        raise KeyError("x")
    assert signal.getsignal(signal.SIGTERM) is _unexpected


def keyboard(pipe):
    return Keyboard(pipe["read"])


def nothing():
    pass


def test_ask_shows_the_prompt_and_returns_one_line(pipe):
    shown = []
    os.write(pipe["write"], b"first\nsecond\n")
    keys = keyboard(pipe)
    assert keys.ask("go?", shown.append, nothing) == "first"
    assert keys.ask("again?", shown.append, nothing) == "second"
    assert shown == ["go?", "again?"]


def test_ask_waits_for_the_whole_line_while_checking_for_a_stop(pipe):
    checks = []

    def check():
        checks.append(True)
        os.write(pipe["write"], b"o" if len(checks) == 1 else b"k\n")

    assert keyboard(pipe).ask("", lambda prompt: None, check) == "ok"
    assert len(checks) == 2


def test_ask_is_cancelled_by_a_signal(pipe):
    stop = StopSignals()
    with catch_stop_signals(stop), pytest.raises(Cancelled):
        keyboard(pipe).ask(
            "go?", lambda prompt: os.kill(os.getpid(), signal.SIGINT), stop.check
        )


def test_ask_raises_when_the_input_ends(pipe):
    os.write(pipe["write"], b"half")
    close(pipe, "write")
    with pytest.raises(EOFError):
        keyboard(pipe).ask("go?", lambda prompt: None, nothing)


def test_enter_is_polled_without_waiting_and_remembered(pipe):
    confirmed = keyboard(pipe).watch_enter()
    assert confirmed() is False
    os.write(pipe["write"], b"x")
    assert confirmed() is False
    os.write(pipe["write"], b"\n")
    assert confirmed() is True
    assert confirmed() is True


def test_ended_input_never_confirms(pipe):
    close(pipe, "write")
    confirmed = keyboard(pipe).watch_enter()
    assert confirmed() is False and confirmed() is False


def test_unreadable_input_never_confirms(pipe):
    keys = keyboard(pipe)
    confirmed = keys.watch_enter()
    close(pipe, "read")
    assert confirmed() is False


def test_typed_ahead_lines_of_a_terminal_are_discarded():
    controller, terminal = os.openpty()
    try:
        os.write(controller, b"\n\n")
        confirmed = Keyboard(terminal).watch_enter()
        assert confirmed() is False
        os.write(controller, b"\n")
        deadline = time.monotonic() + 2.0
        while not confirmed() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert confirmed() is True
    finally:
        os.close(controller)
        os.close(terminal)


def test_a_hang_up_that_ends_the_input_cancels(pipe):
    """A closing terminal ends the input and sends SIGHUP at the same time."""
    stop = StopSignals()

    def hang_up(prompt):
        os.kill(os.getpid(), signal.SIGHUP)

    close(pipe, "write")
    checks = []

    def check():
        # The signal lands after the first look, as the input ends.
        checks.append(True)
        if len(checks) > 1:
            stop.check()
        else:
            hang_up("")

    with catch_stop_signals(stop), pytest.raises(Cancelled):
        keyboard(pipe).ask("go?", lambda prompt: None, check)
