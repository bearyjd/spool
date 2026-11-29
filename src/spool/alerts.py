"""Telling the owner about a notice: terminal, desktop notification and sound.

Every alert goes out from here, so another way of alerting can be added in one
place. The recorder alerts from inside its capture loop, where any wait builds an
audio backlog: nothing here waits for a program or for the terminal.
"""

import contextlib
import logging
import subprocess
import threading
from collections.abc import Callable
from datetime import timedelta
from typing import TextIO

from spool.awake import HOST_EXEC, on_host
from spool.notice import Notice

NOTIFIER = "notify-send"
SOUND_PLAYER = "canberra-gtk-play"  # plays a theme sound, so no file path is needed
SOUND = (SOUND_PLAYER, "--id=dialog-warning")
OUTPUT_WAIT_S = 0.1  # the longest an alert waits for the terminal to take its line

logger = logging.getLogger(__name__)


def required_programs(in_container: bool) -> tuple[str, ...]:
    """The local programs alerts need. Those on the host cannot be checked."""
    return (HOST_EXEC,) if in_container else (NOTIFIER, SOUND_PLAYER)


def spawn_detached(argv: list[str]) -> None:
    """Start ``argv`` in its own session and do not wait for it."""
    process = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # Ctrl-C or hang-up must not cut an alert off
    )
    # Reaped in the background, so a long take collects no dead children.
    threading.Thread(target=process.wait, daemon=True).start()


class Alerter:
    """Sends one notice every way there is. Never raises and never blocks."""

    def __init__(
        self,
        out: TextIO,
        spawn: Callable[[list[str]], None],
        in_container: bool,
    ) -> None:
        self._out, self._spawn, self._in_container = out, spawn, in_container
        self._printer: threading.Thread | None = None  # of the latest line

    def __call__(self, notice: Notice) -> None:
        # The programs go first: they must go out even if the terminal is stuck.
        failures = [
            failure
            for argv in (self._notification(notice), SOUND)
            if (failure := self._start(argv))
        ]
        at = timedelta(seconds=int(notice.at_s))
        lines = [f"ALERT {at}  {notice.message}", *failures]
        self._print("".join(f"{line}\n" for line in lines))

    def _notification(self, notice: Notice) -> tuple[str, ...]:
        return (
            NOTIFIER,
            "--app-name=spool",
            "--urgency=critical",  # stays up until the owner is back
            "--",  # the message is never read as an option
            "Spool",
            notice.message,
        )

    def _start(self, argv: tuple[str, ...]) -> str | None:
        """Start one program; if that fails, the line that says so."""
        try:
            self._spawn(on_host(argv, self._in_container))
        except Exception as error:  # noqa: BLE001 - an alert never ends a take
            return f"  could not start {argv[0]}: {error}"
        return None

    def _print(self, text: str) -> None:
        """Write from another thread, so a paused terminal cannot hold up capture.

        While an earlier line is still stuck this one is not printed; its notice
        stays in the take's record.
        """
        if self._printer is not None and self._printer.is_alive():
            return
        printer = threading.Thread(target=self._write, args=(text,), daemon=True)
        # No thread to be had: the notice stays in the take's record.
        with contextlib.suppress(RuntimeError):
            printer.start()
            self._printer = printer
            printer.join(OUTPUT_WAIT_S)

    def _write(self, text: str) -> None:
        try:
            self._out.write(text)
            self._out.flush()
        except Exception as error:  # noqa: BLE001 - the terminal may be gone
            logger.warning("the alert could not be printed: %s", error)
