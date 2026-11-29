"""Stand-ins for the player and its audio. Everything here is generated."""

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from takes import make_tape

from spool.audio.base import Identity, StreamLost
from spool.limits import BYTES_PER_FRAME, CHANNELS, RATE, Limits
from spool.recorder import Deps, run_take
from spool.repeat import RepeatParams
from spool.take import TakeRecord, create_take_dir, save_take

FULL_SCALE = 32768
QUEUED_READ_S = 0.125  # the most waiting audio that one read returns
PLAYER = Identity("ffff:0001", "SN0001", "1/4")
RESERVE_BYTES = 4096  # the disk reserve of every take run here


def _sine(db: float, frames: int, hz: float) -> np.ndarray:
    """A sine whose peak is ``db`` dBFS; ``-inf`` gives exact zeros."""
    amplitude = 10 ** (db / 20) * FULL_SCALE
    wave = amplitude * np.sin(2 * np.pi * hz * np.arange(frames) / RATE)
    return np.clip(np.round(wave), -FULL_SCALE, FULL_SCALE - 1).astype("<i2")


def tone(
    db: float, seconds: float, hz: float = 440.0, right_db: float | None = None
) -> bytes:
    """Stereo PCM of a sine; ``right_db`` sets the right channel's own level."""
    frames = round(seconds * RATE)
    left = _sine(db, frames, hz)
    right = left if right_db is None else _sine(right_db, frames, hz)
    return np.column_stack((left, right)).tobytes()


def zeros(seconds: float) -> bytes:
    return bytes(round(seconds * RATE) * CHANNELS * 2)


@dataclass(frozen=True)
class Audio:
    """Audio that arrives at the pace it plays."""

    pcm: bytes


@dataclass(frozen=True)
class Late:
    """Audio captured already, delivered without waiting for it to play."""

    pcm: bytes
    read_s: float = 0.0  # how long each read of it takes


@dataclass(frozen=True)
class Stall:
    """Time in which no frames arrive."""

    seconds: float


@dataclass(frozen=True)
class Lost:
    """The read fails."""

    kind: str = "disconnect"


@dataclass(frozen=True)
class Moved:
    """Audio captured from something else: ``to``, or nothing known."""

    to: Identity | None
    pcm: bytes


@dataclass(frozen=True)
class Absent:
    """The stream is lost and the player stays away for a while.

    It comes back as ``back`` (None: as it was), with ``queued`` waiting.
    """

    seconds: float
    back: Identity | None = None
    queued: bytes = b""


@dataclass(frozen=True)
class Overrun:
    """The capture buffer drops audio."""


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.time = start

    def __call__(self) -> float:
        return self.time

    def advance(self, seconds: float) -> None:
        self.time += seconds


class FakeStream:
    """Plays the player's script. An exception in the script is raised by a read.

    Audio queued at open is returned first, whatever the timeout, and takes no
    time: it was captured already. Draining it with read(0) does take time, and
    the player's ``live`` audio is captured meanwhile, joining the queue. A run
    of read(0) calls owes only what was queued at its first call.
    """

    def __init__(self, player: "FakePlayer") -> None:
        self._player = player
        self.identity = player.identity
        self._current: Identity | None = player.identity
        self._overruns = 0
        self._queued, player.queued = player.queued, b""
        self._owed: int | None = None  # bytes the current run of read(0) still owes
        self.closed = False

    def read(self, timeout_s: float) -> bytes:
        self._player.log.append(("read", timeout_s))
        if timeout_s:
            self._owed = None  # a timed read ends a run
        elif self._owed is None:
            self._owed = len(self._queued)  # a run starts: what it owes is fixed
        if timeout_s == 0 and self._owed == 0:
            self._owed = None  # the run is over
            if self._queued:
                return b""  # captured since it started: for the timed reads
        if self._queued:
            return self._next_queued(timeout_s)
        script = self._player.script
        while script and isinstance(script[0], Overrun):
            script.popleft()
            self._overruns += 1
        if not script:
            self._player.clock.advance(timeout_s)
            return b""
        item = script.popleft()
        match item:
            case Audio(pcm):
                self._current = self.identity
                return self._take(pcm, timeout_s, Audio)
            case Late(pcm, read_s):
                self._current = self.identity
                self._player.clock.advance(read_s)
                return self._take(
                    pcm, timeout_s, lambda rest: Late(rest, read_s), paced=False
                )
            case Moved(to, pcm):
                self._current = to
                return self._take(pcm, timeout_s, lambda rest: Moved(to, rest))
            case Stall(seconds):
                passed = min(timeout_s, seconds)
                if seconds > passed:
                    script.appendleft(Stall(seconds - passed))
                self._player.clock.advance(passed)
                return b""
            case Lost(kind):
                raise StreamLost("the fake stream was lost", kind=kind)
            case Absent(seconds, back, queued):
                self._player.absent_until = self._player.clock() + seconds
                self._player.identity = back or self._player.identity
                self._player.queued = queued
                raise StreamLost("the fake player went away")
            case _:
                raise item

    def _next_queued(self, timeout_s: float) -> bytes:
        size = round(QUEUED_READ_S * RATE) * BYTES_PER_FRAME
        if timeout_s == 0:
            size = min(size, self._owed)
        chunk, self._queued = self._queued[:size], self._queued[size:]
        if timeout_s == 0:
            self._owed -= len(chunk)
            self._capture_live(len(chunk))
        return chunk

    def _capture_live(self, size: int) -> None:
        """Capture keeps pace with the drain: as much arrives as was just read."""
        new, self._player.live = self._player.live[:size], self._player.live[size:]
        self._player.clock.advance(len(new) / BYTES_PER_FRAME / RATE)
        self._queued += new

    def _take(self, pcm: bytes, timeout_s: float, again, paced: bool = True) -> bytes:
        """At most ``timeout_s`` of the audio; the rest stays in the script."""
        size = round(timeout_s * RATE) * BYTES_PER_FRAME
        chunk, rest = pcm[:size], pcm[size:]
        if rest:
            self._player.script.appendleft(again(rest))
        if paced:
            self._player.clock.advance(len(chunk) / BYTES_PER_FRAME / RATE)
        return chunk

    def current_identity(self) -> Identity | None:
        return self._current

    def overruns(self) -> int:
        return self._overruns

    def close(self) -> None:
        self.closed = True
        if self._player.close_error:
            raise self._player.close_error


class FakePlayer:
    """A player whose streams share one script; once it is used up, ``stop``."""

    def __init__(
        self,
        script: list,
        clock: FakeClock,
        identity: Identity = PLAYER,
        stop: str = "owner",
        open_error: Exception | None = None,
        close_error: Exception | None = None,
        log: list | None = None,
        queued: bytes = b"",
        live: bytes = b"",
    ) -> None:
        self.script = deque(script)
        self.queued = queued
        self.live = live
        self.clock = clock
        self.identity = identity
        self.stop = stop
        self.open_error = open_error
        self.close_error = close_error
        self.log = [] if log is None else log
        self.absent_until = 0.0
        self.streams: list[FakeStream] = []

    def find(self) -> Identity | None:
        return None if self.clock() < self.absent_until else self.identity

    def open(self, identity: Identity) -> FakeStream:
        self.log.append(("open",))
        if self.open_error:
            raise self.open_error
        if self.find() is None:
            raise StreamLost("the fake player is away")
        self.streams.append(FakeStream(self))
        return self.streams[-1]

    def stop_requested(self) -> str | None:
        return None if self.script else self.stop


class FakeMixer:
    """A volume control that reads back ``offset_db`` away from what was set.

    Given a ``player``, it refuses any instance but the one attached now.
    """

    def __init__(
        self,
        offset_db: float = 0.0,
        error: Exception | None = None,
        log: list | None = None,
        player: FakePlayer | None = None,
    ) -> None:
        self.player = player
        self.offset_db = offset_db
        self.error = error
        self.db = 0.0
        self.calls: list[tuple] = []
        self.log = [] if log is None else log

    def _call(self, *call: object) -> None:
        self.calls.append(call)
        self.log.append(call)
        if self.error:
            raise self.error
        if self.player and call[1] != self.player.identity:
            raise StreamLost("that instance of the fake player is gone")

    def range_db(self, identity: Identity) -> tuple[float, float]:
        self._call("range_db", identity)
        return -12.0, 12.0

    def get_db(self, identity: Identity) -> float:
        self._call("get_db", identity)
        return self.db + self.offset_db

    def set_db(self, identity: Identity, db: float) -> None:
        self._call("set_db", identity, db)
        self.db = db


def harness(
    tmp_path: Path,
    script: list,
    *,
    gain_db: float | None = -6.0,
    cap_s: float = 60.0,
    limits: Limits | None = None,
    repeat: RepeatParams | None = None,
    clock: FakeClock | None = None,
    player: FakePlayer | None = None,
    **deps: object,
) -> tuple[TakeRecord, list, Path]:
    """Run one take and return its record, the notices sent and its folder.

    ``script`` is ignored when a ``player`` is given. Other keywords replace
    fields of ``Deps``.
    """
    clock = clock or FakeClock()
    player = player or FakePlayer(script, clock)
    take_dir = create_take_dir(make_tape(tmp_path), 1)
    record = TakeRecord(1, "recorded", "recording", gain_db=gain_db)
    save_take(take_dir, record)
    notices: list = []
    defaults = {
        "player": player,
        "mixer": FakeMixer(),
        "now": clock,
        "sleep": clock.advance,
        "notify": notices.append,
        "stop_requested": player.stop_requested,
        "play_confirmed": lambda: False,
        "free_bytes": lambda path: 2**40,
        "show": lambda seconds, peak: None,
    }
    done = run_take(
        take_dir,
        record,
        PLAYER,
        cap_s,
        Deps(**(defaults | deps)),
        replace(limits or Limits(), reserve_bytes=RESERVE_BYTES),
        repeat or RepeatParams(),
    )
    return done, notices, take_dir
