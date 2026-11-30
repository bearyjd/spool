"""Faults during capture, and the checks made on the stream and the disk.

A lost, stalled or moved stream is recoverable: the same player is waited for and
capture resumes into a new segment. The input gain and capture overruns are
checked on the stream; lost audio is found by comparing it with the clock.

A full disk ends capture. A reserve file holds space that is freed to finish the
take's audio and record.
"""

import errno
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from spool.audio.base import (
    Identity,
    PlayerBusy,
    SourceError,
    Stream,
    StreamLost,
)
from spool.limits import RATE, Limits
from spool.notice import Notice

if TYPE_CHECKING:
    from spool.recorder import Deps

READ_TIMEOUT_S = 0.25
DRAIN_LIMIT_S = 1.0  # waiting audio is discarded within this, or arming fails
POLL_S = 1.0  # how often an absent player is looked for
# How much audio read as it came must still be short before that means loss.
DROPOUT_CONFIRM_S = 1.0
# A read that waited at least this share of its audio's length found none queued,
# even if it returned as much as it could.
CAUGHT_UP_SHARE = 0.5
RESERVE_FILE = ".reserve"  # in the take's folder
MIB = 2**20

# How each kind of stream loss but a stall is described.
LOSSES = {
    "disconnect": "was lost",
    "restart": "was lost when the stream restarted",
    "error": "failed with an error",
}

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class End:
    """Why capture ends, and the notice that goes with it, if any.

    After a ``recoverable`` end the player is waited for before the take ends.
    """

    reason: str
    kind: str | None = None
    message: str = ""
    recoverable: bool = False


def is_disk_full(error: BaseException) -> bool:
    return isinstance(error, OSError) and error.errno == errno.ENOSPC


def disk_full(message: str) -> End:
    return End("disk_full", "disk_full", message)


def fault_for(error: Exception) -> End:
    """How a failure of the stream, the mixer or the disk ends capture."""
    if is_disk_full(error):
        return disk_full(f"the disk is full: {error}")
    if not isinstance(error, StreamLost):
        return End("error", "interrupted", f"capture failed: {error}")
    if error.kind == "stall":
        message = f"audio frames stopped arriving: {error}"
        return End("stall", "no_frames", message, recoverable=True)
    message = f"the player's audio stream {LOSSES[error.kind]}: {error}"
    return End("disconnect", "disconnected", message, recoverable=True)


def busy(error: Exception) -> End:
    """The refusal of a player that another program holds; it is not waited for."""
    message = f"the player is in use by another program: {error}"
    return End("error", "interrupted", message)


def open_failed(error: Exception) -> End:
    message = f"the player could not be opened: {error}"
    return End("disconnect", "disconnected", message, recoverable=True)


def moved(message: str) -> End:
    return End("moved", "moved", message, recoverable=True)


def stalled(seconds: float) -> End:
    message = f"no audio frames arrived for {seconds:g} s"
    return End("stall", "no_frames", message, recoverable=True)


def unexpected(error: Exception) -> End:
    """How an error that nothing expects ends capture. Logs it with its trace."""
    logger.error("capture failed unexpectedly", exc_info=error)
    message = f"capture failed unexpectedly: {error!r}"
    return End("error", "interrupted", message)


def close_stream(stream: Stream) -> None:
    try:
        stream.close()
    except Exception as error:
        # Nothing depends on it any more; losing the take would help nobody.
        logger.warning(
            "the capture stream did not close cleanly: %s",
            error,
            exc_info=not isinstance(error, SourceError | OSError),
        )


def hold_reserve(take_dir: Path, size: int) -> None:
    """Take ``size`` bytes of disk space, to be freed when the disk is needed."""
    descriptor = os.open(take_dir / RESERVE_FILE, os.O_WRONLY | os.O_CREAT, 0o666)
    try:
        os.posix_fallocate(descriptor, 0, size)
    finally:
        os.close(descriptor)


def free_reserve(take_dir: Path) -> None:
    """Remove the reserve, if there is one."""
    try:
        (take_dir / RESERVE_FILE).unlink(missing_ok=True)
    except OSError as error:
        # It only wastes space; the take matters more.
        logger.warning("the disk reserve could not be removed: %s", error)


@dataclass(frozen=True)
class Space:
    """What the checks of free disk space remember."""

    checked_at: float | None = None
    low: bool = False  # reported, and not back above the warning level since


def check_space(
    space: Space, take_dir: Path, deps: "Deps", limits: Limits, at_s: float
) -> tuple[Space, tuple[Notice, ...], End | None]:
    """Check free space if that is due; the End if too little is left to go on.

    Low space is reported once until there is enough again. So is space that
    cannot be checked, which does not end capture: a full disk fails the writes.
    """
    now = deps.now()
    if space.checked_at is not None and now - space.checked_at < limits.disk_check_s:
        return space, (), None
    try:
        free = deps.free_bytes(take_dir)
    except OSError as error:
        message = f"the free disk space could not be checked: {error}"
    else:
        left = f"{free // MIB} MiB of disk space is left"
        if free < limits.disk_floor_bytes:
            end = disk_full(f"only {left}; recording has ended")
            return Space(now, True), (), end
        if free >= limits.disk_warn_bytes:
            return Space(now), (), None
        message = (
            f"only {left}; recording ends below {limits.disk_floor_bytes // MIB} MiB"
        )
    notices = () if space.low else (Notice("disk_low", at_s, message),)
    return Space(now, True), notices, None


def _holds(found: float, gain_db: float, limits: Limits) -> bool:
    # Written this way round so that a read-back of NaN is refused too.
    return abs(found - gain_db) <= limits.gain_tolerance_db


def _discard_waiting(stream: Stream, deps: "Deps") -> End | None:
    """Drop the audio captured while the gain was not yet verified."""
    give_up_at = deps.now() + DRAIN_LIMIT_S
    while stream.read(0):
        if deps.now() >= give_up_at:
            message = "audio from before the gain was verified kept arriving"
            return End("error", "interrupted", message)
    return None


def arm(
    stream: Stream,
    identity: Identity,
    gain_db: float | None,
    deps: "Deps",
    limits: Limits,
) -> End | None:
    """Check an opened stream and set the gain; None if it may now be recorded.

    No audio may be kept before this passes. A ``gain_db`` of None leaves the
    mixer alone. Raises SourceError or OSError if the stream or the mixer fails.
    """
    if not stream.identity.same_player(identity):
        return moved("the audio stream is not from the expected player")
    if gain_db is None:
        return None
    deps.mixer.set_db(stream.identity, gain_db)
    found = deps.mixer.get_db(stream.identity)
    if not _holds(found, gain_db, limits):
        message = f"the input gain reads back as {found:.1f} dB, not {gain_db:.1f} dB"
        return End("error", "gain_changed", message)
    return _discard_waiting(stream, deps)


def _wait_over(deps: "Deps", deadline: float) -> bool:
    return deps.stop_requested() is not None or deps.now() >= deadline


def _first_bytes(
    stream: Stream, deps: "Deps", limits: Limits, deadline: float
) -> bytes:
    """The first audio of a reopened stream; b"" if none that may be kept came."""
    give_up_at = min(deadline, deps.now() + limits.stall_s)
    while not _wait_over(deps, give_up_at):
        chunk = stream.read(READ_TIMEOUT_S)
        if chunk:
            return chunk if stream.current_identity() == stream.identity else b""
    return b""


def _reopen(
    current: Identity,
    identity: Identity,
    gain_db: float | None,
    deps: "Deps",
    limits: Limits,
    deadline: float,
    armed: Callable[[int], object],
) -> tuple[Stream, bytes] | str:
    """The armed stream and its first audio, or why there is none."""
    stream = deps.player.open(current)
    chunk = b""
    try:
        refused = arm(stream, identity, gain_db, deps, limits)
        if refused is None:
            armed(stream.overruns())
            chunk = _first_bytes(stream, deps, limits, deadline)
    finally:
        if not chunk:
            close_stream(stream)
    if chunk:
        return stream, chunk
    if refused is None:
        return "no audio that could be kept arrived from it"
    return refused.message


def _try_resume(
    identity: Identity,
    gain_db: float | None,
    deps: "Deps",
    limits: Limits,
    deadline: float,
    armed: Callable[[int], object],
) -> tuple[Stream, bytes] | str | None:
    """One try at recording the player again.

    The stream and its first audio; else why the player, though found, cannot be
    recorded; None if it is absent. Raises SourceError or OSError if it cannot be
    looked for.
    """
    current = deps.player.find()
    if current is None or not current.same_player(identity):
        return None
    try:
        return _reopen(current, identity, gain_db, deps, limits, deadline, armed)
    except PlayerBusy as error:
        return busy(error).message
    except (SourceError, OSError) as error:
        return str(error) or type(error).__name__


def wait_for_player(
    identity: Identity,
    gain_db: float | None,
    deps: "Deps",
    limits: Limits,
    deadline: float,
    armed: Callable[[int], object] = lambda overruns: None,
    refused: Callable[[str | None], object] = lambda reason: None,
    polled: Callable[[], object] = lambda: None,
) -> tuple[Stream, bytes] | None:
    """Look for the same player each second until it records again.

    The stream returned is open, armed and has delivered the bytes returned with
    it, which are to be written first. None once a stop is asked for or
    ``deadline``, a time on ``deps.now``, has come. Whatever goes wrong with the
    player or the mixer means that it is not back yet.

    ``armed`` is given a stream's overrun count as soon as it has been drained;
    the last count given is that of the stream returned. ``refused`` is given,
    after each try that did not succeed, why the player that was found cannot be
    recorded, or None if it is absent or could not be looked for. Each new reason
    is logged. ``polled`` is called before each try.
    """
    last: str | None = None
    while not _wait_over(deps, deadline):
        polled()
        try:
            found = _try_resume(identity, gain_db, deps, limits, deadline, armed)
        except (SourceError, OSError) as error:  # nothing is learnt of the player
            logger.info("the player is not back yet: %s", error)
            refused(None)  # an earlier reason may no longer hold
        else:
            if isinstance(found, tuple):
                return found
            if found is not None and found != last:
                logger.warning("the player cannot be recorded again yet: %s", found)
            last = found
            refused(last)
        if not _wait_over(deps, deadline):
            # The deadline may pass between the check and here.
            deps.sleep(max(0.0, min(POLL_S, deadline - deps.now())))
    return None


@dataclass(frozen=True)
class Watch:
    """What the checks on an open stream remember."""

    checked_at: float
    overruns: int  # the stream's count when last seen
    gain_wrong: bool = False


def _check_overruns(
    watch: Watch, stream: Stream, at_s: float
) -> tuple[Watch, tuple[Notice, ...]]:
    count = stream.overruns()
    if count <= watch.overruns:
        return watch, ()
    message = "the capture buffer overran and audio was lost"
    return replace(watch, overruns=count), (Notice("overrun", at_s, message),)


def _restore_gain(
    identity: Identity, gain_db: float, deps: "Deps", limits: Limits
) -> tuple[str | None, bool]:
    """What to report, if anything, and whether the gain now holds."""
    found = deps.mixer.get_db(identity)
    if _holds(found, gain_db, limits):
        return None, True
    deps.mixer.set_db(identity, gain_db)
    changed = f"the input gain changed to {found:.1f} dB"
    if _holds(deps.mixer.get_db(identity), gain_db, limits):
        return f"{changed}; it was restored to {gain_db:.1f} dB", True
    return f"{changed} and could not be restored to {gain_db:.1f} dB", False


def _check_gain(
    watch: Watch,
    identity: Identity,
    gain_db: float | None,
    deps: "Deps",
    limits: Limits,
    at_s: float,
) -> tuple[Watch, tuple[Notice, ...]]:
    """Restore a changed gain. A gain that stays wrong is reported only once.

    Raises StreamLost if the device is gone.
    """
    if gain_db is None:
        return watch, ()
    try:
        message, holds = _restore_gain(identity, gain_db, deps, limits)
    except StreamLost:
        raise
    except (SourceError, OSError) as error:
        message, holds = f"the input gain could not be checked: {error}", False
    notices = ()
    if message is not None and (holds or not watch.gain_wrong):
        notices = (Notice("gain_changed", at_s, message),)
    return replace(watch, gain_wrong=not holds), notices


def check_stream(
    watch: Watch,
    stream: Stream,
    gain_db: float | None,
    deps: "Deps",
    limits: Limits,
    at_s: float,
) -> tuple[Watch, tuple[Notice, ...]]:
    """The periodic checks of overruns and gain.

    Raises SourceError or OSError if the stream or its device cannot be asked.
    """
    watch, overruns = _check_overruns(watch, stream, at_s)
    watch, gain = _check_gain(watch, stream.identity, gain_db, deps, limits, at_s)
    return watch, (*overruns, *gain)


def final_checks(
    watch: Watch,
    stream: Stream,
    gain_db: float | None,
    deps: "Deps",
    limits: Limits,
    at_s: float,
) -> tuple[Notice, ...]:
    """The same checks at a segment's end, as far as they can still be made."""
    notices: tuple[Notice, ...] = ()
    try:
        watch, notices = _check_overruns(watch, stream, at_s)
        _, gain = _check_gain(watch, stream.identity, gain_db, deps, limits, at_s)
        notices = (*notices, *gain)
    except (SourceError, OSError) as error:
        # Usual after a fault: the device that was lost cannot be asked.
        logger.info("the stream could not be checked at its end: %s", error)
    return notices


def _caught_up(frames: int, waited_s: float) -> bool:
    """Whether a timed read of the capture loop left no audio waiting.

    A short read did, however long the pass before it took (see ``Stream.read``).
    """
    short = frames < round(READ_TIMEOUT_S * RATE)
    return short or waited_s >= frames / RATE * CAUGHT_UP_SHARE


@dataclass(frozen=True)
class Dropout:
    """One segment's accepted audio against the clock, to find silent loss.

    Time runs from the first accepted bytes. ``frames`` are those accepted after
    them.

    A shortfall may only be late audio that is still waiting to be read, so it
    means loss once capture has caught up: it goes on over later reads that left
    none waiting, or reads come back empty and capture is then stopped. Waiting
    audio comes at once and in full reads, however long the pass around each
    takes, and ends the shortfall.
    """

    started_at: float
    latest_at: float
    frames: int = 0
    reported: bool = False
    short_from_s: float | None = None  # take time at which a shortfall first showed
    held_s: float = 0.0  # audio since then from reads that had caught up
    empty_at: float | None = None  # the last empty read since the latest audio

    def _shortfall(self, until: float, limits: Limits) -> float | None:
        """The seconds of audio missing at ``until``, if more than is tolerated."""
        elapsed = until - self.started_at
        missing = elapsed - self.frames / RATE
        drift = elapsed * limits.dropout_tolerance_ppm / 1e6
        return missing if missing > limits.dropout_jitter_s + drift else None

    def _report(
        self, until: float, limits: Limits, at_s: float
    ) -> tuple["Dropout", tuple[Notice, ...]]:
        missing = self._shortfall(until, limits)
        if self.reported or missing is None:
            return self, ()
        message = f"about {missing:.1f} s of audio is missing; it may have been lost"
        first_s = at_s if self.short_from_s is None else self.short_from_s
        return replace(self, reported=True), (Notice("dropout", first_s, message),)

    def accept(
        self, now: float, waited_s: float, frames: int, limits: Limits, at_s: float
    ) -> tuple["Dropout", tuple[Notice, ...]]:
        """The state after more audio, and the notice if loss now shows.

        ``waited_s`` is how long the read that returned it took.
        """
        total = self.frames + frames
        seen = replace(self, latest_at=now, frames=total, empty_at=None)
        if seen._shortfall(now, limits) is None:
            return replace(seen, short_from_s=None, held_s=0.0), ()
        if self.short_from_s is None:
            # This may be the first of the late audio: later reads will tell.
            return replace(seen, short_from_s=at_s), ()
        if not _caught_up(frames, waited_s):
            return seen, ()  # it was queued: more may be
        held_s = self.held_s + frames / RATE
        seen = replace(seen, held_s=held_s)
        if held_s < DROPOUT_CONFIRM_S:
            return seen, ()
        return seen._report(now, limits, at_s)

    def empty(self, now: float) -> "Dropout":
        """The state after a read that found no audio waiting."""
        return replace(self, empty_at=now)

    def ended(self, limits: Limits, at_s: float, stopped: bool) -> tuple[Notice, ...]:
        """The notice due at the segment's end, if loss was not reported before.

        ``stopped`` says that a stop or a time limit ended capture, not a fault;
        the empty reads of a fault are part of it, and it has its own alert. A
        shortfall that no later read has borne out is not judged.
        """
        if stopped and self.empty_at is not None:
            return self._report(self.empty_at, limits, at_s)[1]
        if self.held_s > 0:
            return self._report(self.latest_at, limits, at_s)[1]
        return ()
