"""``spool record``: from the first check to the saved take.

Until the take exists a stop signal cancels, and a volume that calibration was
changing is put back. From then on it only asks the take to stop.

Nothing here waits for the terminal, and what is logged goes to a file in the
library.
"""

import contextlib
import logging
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from datetime import timedelta
from functools import partial
from io import TextIOWrapper
from pathlib import Path
from typing import TextIO

from spool import alerts, awake
from spool.audio.base import Identity, Mixer, Player, PlayerBusy, SourceError, Stream
from spool.calibrate import CalibrationResult, calibrate
from spool.card import load_card
from spool.faults import busy, close_stream
from spool.fsutil import open_own_file
from spool.library import LibraryError, is_managed_tape, safe_path, tape_dir
from spool.limits import RATE, Limits, cap_seconds
from spool.lock import Busy, RecordingLock
from spool.notice import Notice
from spool.preflight import PreflightError, preflight
from spool.reconcile import recover_and_warn
from spool.recorder import Deps, run_take
from spool.settings import Settings
from spool.take import (
    TAKES_FOLDER,
    TakeRecord,
    create_take_dir,
    load_take,
    next_take_number,
    save_take,
)
from spool.terminal import (
    Cancelled,
    Keyboard,
    StopSignals,
    Terminal,
    catch_stop_signals,
)

CALIBRATION_WINDOW_S = 15.0
OVERRIDE = "override"  # typed to record after a failed calibration
CARD_FILE = "card.toml"
LOG_FOLDER = "logs"  # in the tape's folder, one file for each take
PROGRAM_LOG = "spool.log"  # in the library
APPEND_FLAGS = os.O_WRONLY | os.O_APPEND | os.O_CREAT  # of both logs
CONTAINER_MARKERS = ("/run/.containerenv", "/.dockerenv")

COMPLETE_EXIT = 0
REFUSED_EXIT = 1
INTERRUPTED_EXIT = 2
CANCELLED_EXIT = 130

logger = logging.getLogger(__name__)

# The player, its volume control and the programs capturing it needs.
Backend = tuple[Player, Mixer, tuple[str, ...]]


class Refused(Exception):
    """The recording will not start, for the reason given."""


REFUSALS = (
    Refused,
    awake.AwakeError,
    Busy,
    LibraryError,
    SourceError,
    OSError,
    ValueError,
)


@dataclass(frozen=True)
class RecordIO:
    """What a recording touches outside the library and the backend."""

    ask: Callable[[str], str]  # shows a prompt and waits for the answer
    out: TextIO
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    alerter: Callable[[Notice], None]  # must neither raise nor block
    keep_awake: Callable[[], AbstractContextManager]
    signals: Callable[[], AbstractContextManager[StopSignals]]
    watch_enter: Callable[[], Callable[[], bool]]  # a poll that never waits
    in_container: bool
    free_bytes: Callable[[Path], int]
    which: Callable[[str], str | None]  # finds a local program
    run: Callable[..., subprocess.CompletedProcess]  # asks the host for one
    calibration_window_s: float = CALIBRATION_WINDOW_S
    boot_clock: Callable[[], float] | None = None  # runs while the computer sleeps


@dataclass(frozen=True)
class _Session:
    library: Path
    player: Player
    mixer: Mixer
    programs: tuple[str, ...]
    io: RecordIO
    limits: Limits
    terminal: Terminal
    stop: StopSignals


@dataclass(frozen=True)
class _Level:
    """How calibration left the player, and what the take is to keep of it."""

    identity: Identity
    gain_db: float | None  # None leaves the volume alone
    result: CalibrationResult
    overridden: bool = False


@dataclass(frozen=True)
class _Take:
    """A take that has been created."""

    folder: Path
    record: TakeRecord
    log: Path


def detect_container(markers: tuple[str, ...] = CONTAINER_MARKERS) -> bool:
    return any(os.path.exists(marker) for marker in markers)


def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def terminal_io(stdin: int, out: TextIO, in_container: bool) -> RecordIO:
    """The real surroundings of one recording, typed at the descriptor ``stdin``."""
    stop, keyboard, prompts = StopSignals(), Keyboard(stdin), Terminal(out)
    return RecordIO(
        ask=lambda prompt: keyboard.ask(prompt, prompts.prompt, stop.check),
        out=out,
        clock=time.monotonic,
        sleep=time.sleep,
        alerter=alerts.Alerter(out, alerts.spawn_detached, in_container),
        keep_awake=partial(awake.keep_awake, awake.inhibit_command(in_container)),
        signals=lambda: catch_stop_signals(stop),
        watch_enter=keyboard.watch_enter,
        in_container=in_container,
        free_bytes=_free_bytes,
        which=shutil.which,
        run=subprocess.run,
        boot_clock=partial(time.clock_gettime, time.CLOCK_BOOTTIME),
    )


class _ProgramLog(logging.FileHandler):
    """The log in the library, never written through a link."""

    def _open(self) -> TextIOWrapper:
        """Open the log to append to it, or the null device if it is refused.

        ``open_own_file`` says what is refused. Nothing is said of it, since the
        terminal must not be waited for.
        """
        try:
            descriptor = open_own_file(self.baseFilename, APPEND_FLAGS)
        except OSError:
            return open(os.devnull, "w", encoding="utf-8")
        return open(descriptor, "w", encoding="utf-8", errors="replace")


@contextlib.contextmanager
def _logging_into(library: Path) -> Iterator[None]:
    """Send what is logged to a file in the library, never to a standard stream.

    A thread that logged to a paused terminal would block. A library that does
    not exist is not created: nothing is kept of what is logged.
    """
    handler: logging.Handler = logging.NullHandler()
    if library.is_dir():
        # Only the folder is resolved: resolving the name too would follow a link.
        handler = _ProgramLog(safe_path(library) / PROGRAM_LOG, delay=True)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s"))
    root, raising = logging.getLogger(), logging.raiseExceptions
    logging.raiseExceptions = False  # a full disk must not print to the terminal
    logging.captureWarnings(True)
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        with contextlib.suppress(OSError):
            handler.close()
        logging.captureWarnings(False)
        logging.raiseExceptions = raising


def _recover(session: _Session) -> None:
    """Recover what an earlier recorder left behind, and say so."""

    def warn(message: str) -> None:
        session.terminal.line(f"warning: {message}")

    recover_and_warn(session.library, warn)


def _tape_folder(library: Path, number: str) -> Path:
    folder = tape_dir(library, number)
    if not is_managed_tape(library / number):
        raise Refused(
            f"{library / number} is not a Spool tape; create one with: "
            f"spool new {number}"
        )
    return folder


def _destination(tape: Path) -> Path:
    """The folder whose filesystem a new take of the tape will be written to.

    Either may be a link to another filesystem than the library's.
    """
    takes = tape / TAKES_FOLDER
    return takes if takes.is_dir() else tape


def _preflight(session: _Session, tape: Path, cap_s: float) -> Identity:
    io, contained = session.io, session.io.in_container
    required = (
        *session.programs,
        *alerts.required_programs(contained),
        *awake.required_programs(contained),
    )
    on_host = (*alerts.host_programs(contained), *awake.host_programs(contained))
    identity = preflight(
        session.player,
        io.free_bytes,
        _destination(tape),
        cap_s,
        tuple(dict.fromkeys(required)),
        session.limits,
        io.clock,
        which=io.which,
        host_required=tuple(dict.fromkeys(on_host)),
        run=io.run,
    )
    session.stop.check()
    return identity


def _volume(mixer: Mixer, identity: Identity) -> float | None:
    """The input volume now, or None if it cannot be read."""
    try:
        found = float(mixer.get_db(identity))
    except (SourceError, OSError) as error:
        logger.warning("the input volume cannot be read: %s", error)
        return None
    return found if math.isfinite(found) else None


def _put_back(session: _Session, identity: Identity, start_db: float | None) -> None:
    if start_db is None:
        return
    try:
        session.mixer.set_db(identity, start_db)
    except (SourceError, OSError) as error:
        session.terminal.line(
            f"warning: the input volume could not be put back to {start_db:.1f} dB: "
            f"{error}"
        )


class _Cancellable:
    """A stream whose reads give up once a stop has been asked for."""

    def __init__(self, stream: Stream, check: Callable[[], object]) -> None:
        self._stream, self._check = stream, check
        self.identity = stream.identity

    def read(self, timeout_s: float) -> bytes:
        self._check()
        return self._stream.read(timeout_s)

    def current_identity(self) -> Identity | None:
        return self._stream.current_identity()

    def overruns(self) -> int:
        return self._stream.overruns()

    def close(self) -> None:
        self._stream.close()


def _measure(session: _Session, stream: Stream) -> CalibrationResult:
    """Calibrate; if that is cut short, put the volume back where it began."""
    start_db = _volume(session.mixer, stream.identity)
    try:
        result = calibrate(
            _Cancellable(stream, session.stop.check),
            session.mixer,
            session.limits,
            session.io.calibration_window_s,
            now=session.io.clock,
        )
        session.stop.check()
    except BaseException:
        _put_back(session, stream.identity, start_db)
        raise
    return result


def _calibrate(session: _Session, identity: Identity) -> _Level:
    """Set the volume for a loud passage; the owner may override a failure."""
    session.io.ask(
        "Play a loud passage from whichever side is loaded, then press Enter."
    )
    session.stop.check()
    try:
        stream = session.player.open(identity)
    except PlayerBusy as error:
        raise Refused(busy(error).message) from error
    try:
        if not stream.identity.same_player(identity):
            raise Refused("the audio stream is not from the expected player")
        session.terminal.line("setting the input volume; leave the tape playing")
        result = _measure(session, stream)
    finally:
        close_stream(stream)
    if result.ok:
        return _Level(stream.identity, result.gain_db, result)
    return _override(session, stream.identity, result)


def _unreadable(reason: str) -> Refused:
    return Refused(f"the input volume cannot be read: {reason}; nothing was recorded")


def _override_volume(session: _Session, identity: Identity) -> tuple[Identity, float]:
    """The player as it is attached now, and its input volume; refuses without one.

    A volume that cannot be read may mean the player was plugged in again, so it
    is looked for once more.
    """
    gain_db = _volume(session.mixer, identity)
    if gain_db is not None:
        return identity, gain_db
    try:
        current = session.player.find()
    except (SourceError, OSError) as error:
        raise _unreadable(f"the player could not be looked for: {error}") from error
    if current is None:
        raise _unreadable("the player was not found")
    if not current.same_player(identity):
        raise _unreadable("a different player was found")
    gain_db = _volume(session.mixer, current)
    if gain_db is None:
        raise _unreadable("the player was found but its volume still cannot be read")
    return current, gain_db


def _override(
    session: _Session, identity: Identity, result: CalibrationResult
) -> _Level:
    session.terminal.line("calibration failed:")
    for problem in result.problems:
        session.terminal.line(f"  {problem}")
    answer = session.io.ask(f"Type {OVERRIDE} to record anyway; anything else stops:")
    session.stop.check()
    if answer.strip() != OVERRIDE:
        raise Refused("calibration failed; nothing was recorded")
    # Not the result's volume: that may never have been read, or be out of date.
    identity, gain_db = _override_volume(session, identity)
    return _Level(identity, gain_db, result, overridden=True)


def _hold_new_take(lock: RecordingLock, take_dir: Path) -> None:
    """Lock a take folder just made; if that fails, give its number back."""
    try:
        lock.hold(take_dir)
    except BaseException:
        try:
            take_dir.rmdir()  # only ever an empty folder
        except OSError as error:
            logger.warning("the empty take folder was left behind: %s", error)
        raise


def _create_take(
    session: _Session, lock: RecordingLock, folder: Path, tape: str, level: _Level
) -> _Take:
    session.stop.check()  # the last moment at which a signal cancels
    number = next_take_number(folder)
    logs = safe_path(folder / LOG_FOLDER)
    logs.mkdir(exist_ok=True)  # before the take: without its log none is made
    lock.describe(tape, number)  # before the folder exists, so it is seen as live
    take_dir = create_take_dir(folder, number)
    _hold_new_take(lock, take_dir)  # before the record, so no one recovers it
    record = TakeRecord(
        number,
        "recorded",
        "recording",
        gain_db=level.gain_db,
        calibration=asdict(level.result),
        flags=("calibration_override",) if level.overridden else (),
    )
    save_take(take_dir, record)
    return _Take(take_dir, record, logs / f"take-{number:02d}.log")


def _clock(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))


def _append_log(path: Path, notice: Notice) -> None:
    message = " ".join(notice.message.splitlines())
    line = f"{_clock(notice.at_s)}  {notice.kind}: {message}\n"
    try:
        descriptor = open_own_file(path, APPEND_FLAGS)
        with open(descriptor, "w", encoding="utf-8", errors="replace") as file:
            file.write(line)
    except Exception:  # whatever it is, the take goes on
        logger.warning("the take log %s could not be written", path, exc_info=True)


def _deps(session: _Session, log: Path, confirmed: Callable[[], bool]) -> Deps:
    io, terminal = session.io, session.terminal

    def notify(notice: Notice) -> None:
        io.alerter(notice)  # first: it waits for neither the terminal nor the disk
        terminal.end_progress()
        _append_log(log, notice)

    def show(seconds: float, peak: float) -> None:
        terminal.progress(f"recording {_clock(seconds)}  peak {peak:6.1f} dBFS")

    return Deps(
        player=session.player,
        mixer=session.mixer,
        now=io.clock,
        notify=notify,
        stop_requested=session.stop.requested,
        play_confirmed=confirmed,
        free_bytes=io.free_bytes,
        show=show,
        sleep=io.sleep,
        boot=io.boot_clock,
    )


def _capture(
    session: _Session, take: _Take, identity: Identity, cap_s: float
) -> TakeRecord | None:
    """Run the take; None if how it ended could not be saved."""
    confirmed = session.io.watch_enter()
    session.terminal.line(
        f"take {take.record.number:02d} is recording: press play (Enter to confirm); "
        "no rewind is needed. Ctrl-C stops."
    )
    deps = _deps(session, take.log, confirmed)
    try:
        return run_take(
            take.folder, take.record, identity, cap_s, deps, session.limits
        )
    except Exception as error:
        logger.exception("the take could not be saved")
        session.terminal.line(f"error: the take could not be saved: {error}")
        return None


def _unfinished(take: _Take) -> str:
    number = take.record.number
    return (
        f"take {number:02d} is not finished; its audio is kept in {take.folder}. "
        "Run `spool status` to recover it."
    )


def _unsaved(take: _Take) -> str:
    """What can be said of a take whose end could not be saved.

    A save can fail after the new record is already in place.
    """
    number = take.record.number
    try:
        status = load_take(take.folder).status
    except (OSError, ValueError) as error:
        logger.warning("the take record could not be read back: %s", error)
        return (
            f"take {number:02d} could not be saved and its record cannot be read; "
            f"its audio is kept in {take.folder}. Check `spool status`."
        )
    if status == "recording":
        return _unfinished(take)
    return (
        f"take {number:02d} could not be saved; the record on disk reads {status} "
        f"and could not be updated. Its audio is kept in {take.folder}. "
        "Check `spool status`."
    )


def _summarise(session: _Session, take: _Take, record: TakeRecord | None) -> int:
    say, number = session.terminal.line, take.record.number
    if record is None or record.status == "recording":
        say(_unsaved(take) if record is None else _unfinished(take))
        return INTERRUPTED_EXIT
    length = _clock(sum(segment.frames for segment in record.segments) // RATE)
    say(f"take {number:02d}: {record.status} ({record.stop_reason}), {length}")
    if record.flags:
        say(f"flags: {', '.join(flag.replace('_', ' ') for flag in record.flags)}")
    say(f"saved in {take.folder}")
    return COMPLETE_EXIT if record.status == "complete" else INTERRUPTED_EXIT


def _record_tape(session: _Session, number: str) -> int:
    _recover(session)
    folder = _tape_folder(session.library, number)
    cap_s = cap_seconds(load_card(folder / CARD_FILE).tape_minutes)
    session.stop.check()
    # The lock is held until the take is saved; the summary comes after.
    with RecordingLock.acquire(session.library) as lock, session.io.keep_awake():
        session.stop.check()
        level = _calibrate(session, _preflight(session, folder, cap_s))
        take = _create_take(session, lock, folder, number, level)
        record = _capture(session, take, level.identity, cap_s)
    return _summarise(session, take, record)


def _say_refusal(terminal: Terminal, error: Exception) -> None:
    if isinstance(error, PreflightError):
        problems = error.problems
    elif isinstance(error, EOFError):
        problems = ("input ended before the question was answered",)
    else:
        problems = (str(error),)
    for problem in problems:
        terminal.line(f"error: {problem}")


def record(
    number: str, settings: Settings, backend: Backend, io: RecordIO, limits: Limits
) -> int:
    """Record a new take of tape ``number``, and return the exit status.

    0: the take is complete. 2: it is interrupted, or could not be finished or
    saved. 1: refused. 130: cancelled before the take existed.
    """
    terminal = Terminal(io.out)
    with io.signals() as stop:
        session = _Session(settings.library, *backend, io, limits, terminal, stop)
        try:
            with _logging_into(settings.library):
                return _record_tape(session, number)
        except Cancelled:
            pass
        except (EOFError, PreflightError, *REFUSALS) as error:
            # A stop that was asked for is the real reason, whatever then failed.
            if stop.requested() is None:
                _say_refusal(terminal, error)
                return REFUSED_EXIT
        terminal.line("cancelled")
        return CANCELLED_EXIT
