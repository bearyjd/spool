"""The owner's terminal: output, keyboard input and stop signals.

A terminal can be paused or closed while a take is recorded, so output never
waits for it and never raises. Input is polled, and a signal only sets a flag.
"""

import contextlib
import logging
import os
import select
import signal
import termios
import threading
from collections.abc import Callable, Iterator
from typing import Any, TextIO

from spool.alerts import OUTPUT_WAIT_S

POLL_S = 0.1  # how often a prompt looks for a stop signal
READ_BYTES = 1024
NEW_LINE = "\r\x1b[K"  # back to the start of the line, and clear it
STOP_REASONS: dict[int, str] = {
    signal.SIGINT: "owner",
    signal.SIGTERM: "terminated",
    signal.SIGHUP: "terminated",
}

logger = logging.getLogger(__name__)


class Terminal:
    """Writes from another thread, and drops what a stuck terminal cannot take.

    A real file is written below its stream, for the reason the alerts are: a
    thread stuck inside the stream at exit would hold its lock.
    """

    def __init__(self, out: TextIO) -> None:
        self._out = out
        self._writer: threading.Thread | None = None  # of the latest text
        self._midline = False  # a progress line is showing
        self._failed = False

    def line(self, text: str) -> None:
        start = "\n" if self._midline else ""
        self._midline = False
        self._send(f"{start}{text}\n", OUTPUT_WAIT_S)

    def prompt(self, text: str) -> None:
        """A question, with the answer to be typed after it."""
        self.end_progress()
        self._send(f"{text} ", OUTPUT_WAIT_S)

    def progress(self, text: str) -> None:
        """Replace the progress line, without waiting at all."""
        self._midline = True
        self._send(f"{NEW_LINE}{text}", 0.0)

    def end_progress(self) -> None:
        """Leave the progress line showing, so other output starts below it."""
        if self._midline:
            self._midline = False
            self._send("\n", OUTPUT_WAIT_S)

    def _send(self, text: str, wait_s: float) -> None:
        """Write ``text``, waiting at most ``wait_s`` before and after.

        Nothing is queued: while earlier text is stuck, this is dropped.
        """
        if self._writer is not None:
            self._writer.join(wait_s)
            if self._writer.is_alive():
                return
        writer = threading.Thread(target=self._write, args=(text,), daemon=True)
        with contextlib.suppress(RuntimeError):  # no thread to be had
            writer.start()
            self._writer = writer
            writer.join(wait_s)

    def _write(self, text: str) -> None:
        try:
            try:
                descriptor = self._out.fileno()
            except (AttributeError, OSError, ValueError):  # no file behind it
                self._out.write(text)
                self._out.flush()
                return
            encoding = getattr(self._out, "encoding", None) or "utf-8"
            left = memoryview(text.encode(encoding, errors="replace"))
            while left:
                left = left[os.write(descriptor, left) :]
        except Exception as error:  # noqa: BLE001 - the terminal may be gone
            if not self._failed:  # once: progress comes several times a second
                self._failed = True
                logger.warning("the terminal could not be written: %s", error)


class Keyboard:
    """Lines typed at a descriptor, read without ever blocking for long."""

    def __init__(self, descriptor: int) -> None:
        self._descriptor = descriptor
        self._pending = b""

    def ask(
        self,
        prompt: str,
        show: Callable[[str], object],
        check: Callable[[], object],
    ) -> str:
        """Show the prompt and wait for a line typed after it.

        ``check`` is called while waiting and may raise to give up. Raises
        EOFError if the input ends.
        """
        self._discard()
        show(prompt)
        while True:
            check()
            try:
                line = self._line(POLL_S)
            except (EOFError, OSError):
                check()  # a hang-up ends the input and asks for a stop as well
                raise
            if line is not None:
                return line

    def watch_enter(self) -> Callable[[], bool]:
        """A poll that says whether Enter has been pressed from now on."""
        self._discard()
        pressed = False

        def confirmed() -> bool:
            nonlocal pressed
            if not pressed:
                try:
                    pressed = self._line(0) is not None
                except (EOFError, OSError):  # a closed terminal confirms nothing
                    return False
            return pressed

        return confirmed

    def _discard(self) -> None:
        """Drop what was typed ahead at a terminal: it answers no new question."""
        if not os.isatty(self._descriptor):
            return
        self._pending = b""
        # A terminal that has gone away has nothing to discard.
        with contextlib.suppress(termios.error):
            termios.tcflush(self._descriptor, termios.TCIFLUSH)

    def _line(self, wait_s: float) -> str | None:
        """The next whole line, if it is there within ``wait_s``."""
        if b"\n" not in self._pending:
            if not select.select([self._descriptor], [], [], wait_s)[0]:
                return None
            data = os.read(self._descriptor, READ_BYTES)
            if not data:
                raise EOFError
            self._pending += data
        line, end, rest = self._pending.partition(b"\n")
        if not end:
            return None
        self._pending = rest
        return line.decode(errors="replace")


class Cancelled(Exception):
    """A stop signal arrived before there was a take to stop."""


class StopSignals:
    """The flag that SIGINT, SIGTERM and SIGHUP set. The first one counts."""

    def __init__(self) -> None:
        self._reason: str | None = None

    def note(self, number: int, frame: object = None) -> None:
        """The signal handler. It only sets the flag."""
        if self._reason is None:
            self._reason = STOP_REASONS[number]

    def requested(self) -> str | None:
        """None, "owner" or "terminated", as the recorder asks."""
        return self._reason

    def check(self) -> None:
        """Raise Cancelled if a stop has been asked for."""
        if self._reason is not None:
            raise Cancelled(self._reason)


@contextlib.contextmanager
def catch_stop_signals(stop: StopSignals) -> Iterator[StopSignals]:
    """Let the stop signals set ``stop`` for the block, and nothing more."""
    previous: dict[int, Any] = {}
    try:
        for number in STOP_REASONS:
            previous[number] = signal.signal(number, stop.note)
        yield stop
    finally:
        for number, handler in previous.items():
            # None is a handler that Python did not install.
            signal.signal(number, signal.SIG_DFL if handler is None else handler)
