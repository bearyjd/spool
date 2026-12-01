"""A stand-in player, owner and surroundings for ``spool record``.

Nothing here opens a device or starts a program. The player is opened three
times by a recording: for the preflight, the calibration and the take.
"""

import contextlib
import io
import signal
import subprocess
from collections.abc import Callable
from dataclasses import replace

from fakes import PLAYER, FakeClock, FakeMixer, tone
from takes import make_tape

from spool.card import Card, save_new
from spool.limits import Limits
from spool.record_cmd import RecordIO, record
from spool.settings import Settings
from spool.take import load_take
from spool.terminal import StopSignals, catch_stop_signals

PREFLIGHT, CALIBRATION, TAKE = 0, 1, 2  # the streams, in the order opened
STOP_AT_READ = 24  # six seconds into the take
BACKEND_PROGRAM = "fake-capture"
LEVEL_DB = -7.5  # peaks inside the calibration target at a volume of 0 dB
WINDOW_S = 0.5


class TapeStream:
    """A tone whose level follows the mixer's volume."""

    def __init__(self, player: "TapePlayer", number: int) -> None:
        self._player, self.number = player, number
        self.identity = player.identity
        self.reads = 0
        self.closed = False

    def read(self, timeout_s: float) -> bytes:
        if not timeout_s:
            return b""
        self.reads += 1
        self._player.on_read(self.number, self.reads)
        self._player.clock.advance(timeout_s)
        return tone(self._player.level_db + self._player.mixer.db, timeout_s)

    def current_identity(self):
        return self.identity

    def overruns(self) -> int:
        return 0

    def close(self) -> None:
        self.closed = True


class TapePlayer:
    def __init__(self, clock: FakeClock, mixer: FakeMixer) -> None:
        self.clock, self.mixer = clock, mixer
        self.identity = PLAYER
        self.level_db = LEVEL_DB
        self.streams: list[TapeStream] = []
        self.open_errors: dict[int, Exception] = {}  # by stream number
        self.on_read: Callable[[int, int], None] = lambda number, reads: None

    def find(self):
        return self.identity

    def open(self, identity) -> TapeStream:
        number = len(self.streams)
        if number in self.open_errors:
            raise self.open_errors[number]
        self.streams.append(TapeStream(self, number))
        return self.streams[-1]


class Rig:
    """One library with tape 002 and everything ``record`` is given.

    The owner presses Ctrl-C (a flag, no real signal) at read ``STOP_AT_READ``
    of the take, counted across its reopened streams, and answers every prompt with ``answers``, then with "".
    """

    def __init__(self, tmp_path, *, tape_minutes: int | None = 60) -> None:
        self.library = tmp_path / "tapes"
        self.tape = make_tape(self.library)
        card = Card("002", "label", tape_minutes=tape_minutes)
        save_new(self.tape / "card.toml", card)
        self.clock = FakeClock()
        self.mixer = FakeMixer()
        self.player = TapePlayer(self.clock, self.mixer)
        self.player.on_read = self.stop_in_take
        self.out = io.StringIO()
        self.stop = StopSignals()
        self.take_reads = 0
        self.prompts: list[str] = []
        self.answers: list[str] = []
        self.on_ask: Callable[[str], None] = lambda prompt: None
        self.alerts: list = []
        self.events: list[str] = []
        self.looked_for: list[str] = []
        self.host_checks: list[list[str]] = []

    def stop_in_take(self, number: int, reads: int) -> None:
        if number >= TAKE:
            self.take_reads += 1
            if self.take_reads >= STOP_AT_READ:
                self.stop.note(signal.SIGINT)

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        self.on_ask(prompt)
        return self.answers.pop(0) if self.answers else ""

    @contextlib.contextmanager
    def keep_awake(self):
        self.events.append("awake")
        try:
            yield
        finally:
            self.events.append("released")

    def which(self, name: str) -> str:
        self.looked_for.append(name)
        return f"/usr/bin/{name}"

    def run_program(self, argv, **options) -> subprocess.CompletedProcess:
        self.host_checks.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    def io(self, **changes) -> RecordIO:
        made = RecordIO(
            ask=self.ask,
            out=self.out,
            clock=self.clock,
            sleep=self.clock.advance,
            alerter=self.alerts.append,
            keep_awake=self.keep_awake,
            signals=lambda: catch_stop_signals(self.stop),
            watch_enter=lambda: lambda: False,
            in_container=False,
            free_bytes=lambda path: 2**40,
            which=self.which,
            run=self.run_program,
            calibration_window_s=WINDOW_S,
        )
        return replace(made, **changes)

    def record(self, number: str = "002", **changes) -> int:
        """Record once. Each call starts without a stop asked for."""
        self.stop, self.take_reads = StopSignals(), 0
        self.player.streams.clear()
        return record(
            number,
            Settings(self.library),
            (self.player, self.mixer, (BACKEND_PROGRAM,)),
            self.io(**changes),
            Limits(reserve_bytes=4096),
        )

    def take(self, number: int = 1):
        return load_take(self.tape / "takes" / f"{number:02d}")

    def takes(self) -> list[str]:
        return sorted(path.name for path in (self.tape / "takes").iterdir())

    def said(self) -> str:
        return self.out.getvalue()
