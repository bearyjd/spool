"""One take: capture from the player until a stop rule or a fault ends it.

The take may start anywhere on the tape. Silence and repeats only alert.
"""

import contextlib
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from spool.audio.base import Identity, Mixer, Player, SourceError, Stream, StreamLost
from spool.levels import peak_db, to_frames
from spool.limits import RATE, Limits
from spool.monitor import Monitor
from spool.notice import Notice
from spool.repeat import RepeatDetector, RepeatParams
from spool.take import Segment, TakeRecord, add_notice, finish, save_take, segment_name
from spool.wav import UnsyncedError, WavWriter

READ_TIMEOUT_S = 0.25
DRAIN_LIMIT_S = 1.0  # waiting audio is discarded within this, or the take ends
DEFAULT_REPEAT = RepeatParams()

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Deps:
    """Everything a take touches outside its own logic."""

    player: Player
    mixer: Mixer
    now: Callable[[], float]
    notify: Callable[[Notice], None]
    stop_requested: Callable[[], str | None]  # None, "owner" or "terminated"
    play_confirmed: Callable[[], bool]
    free_bytes: Callable[[Path], int]
    show: Callable[[float, float], None]  # elapsed seconds, peak dBFS
    save: Callable[[Path, TakeRecord], None] = save_take
    fsync: Callable = os.fsync
    write: Callable = os.write


@dataclass(frozen=True)
class _End:
    """Why capture ends, and the notice that goes with it, if any."""

    reason: str
    kind: str | None = None
    message: str = ""


def _tell(output: Callable[..., None], *args: object) -> None:
    # The terminal may be gone (a closed window, a broken pipe). The take goes
    # on: notices are also kept in its record.
    with contextlib.suppress(OSError, ValueError):
        output(*args)


def _close_stream(stream: Stream) -> None:
    try:
        stream.close()
    except (SourceError, OSError) as error:
        # The take's outcome is already decided; losing it would help nobody.
        logger.warning("the capture stream did not close cleanly: %s", error)


class _Capture:
    """The state of one running take."""

    def __init__(
        self,
        take_dir: Path,
        record: TakeRecord,
        cap_s: float,
        deps: Deps,
        limits: Limits,
        repeat: RepeatParams,
    ) -> None:
        self._take_dir, self._record, self._cap_s = take_dir, record, cap_s
        self._deps, self._limits, self._repeat = deps, limits, repeat
        self._writer: WavWriter | None = None
        self._frames = 0  # accepted so far; take time is counted in audio
        self._monitor = Monitor(limits)
        self._detector: RepeatDetector | None = None
        self._detector_start_s = 0.0
        self._armed_at = 0.0
        self._first_audio_at: float | None = None
        self._unsynced = False  # a sync failed, so durability cannot be promised

    @property
    def _seconds(self) -> float:
        return self._frames / RATE

    def run(self, identity: Identity) -> TakeRecord:
        stream = None
        try:
            try:
                # Opened first: a busy player is refused before any mixer call.
                stream = self._deps.player.open(identity)
                end = self._arm(stream, identity) or self._loop(stream)
            except SourceError as error:
                end = self._fault(error)
            except OSError as error:
                end = _End("error", "interrupted", f"capture failed: {error}")
            return self._finalise(end)
        finally:
            self._release(stream)

    def _arm(self, stream: Stream, identity: Identity) -> _End | None:
        """Check the stream and set the gain. No audio is kept before this passes."""
        if not stream.identity.same_player(identity):
            message = "the audio stream is not from the expected player"
            return _End("moved", "moved", message)
        gain = self._record.gain_db
        if gain is None:
            return None
        self._deps.mixer.set_db(stream.identity, gain)
        found = self._deps.mixer.get_db(stream.identity)
        # Written this way round so that a read-back of NaN is refused too.
        if abs(found - gain) <= self._limits.gain_tolerance_db:
            return self._discard_waiting(stream)
        message = f"the input gain reads back as {found:.1f} dB, not {gain:.1f} dB"
        return _End("error", "gain_changed", message)

    def _discard_waiting(self, stream: Stream) -> _End | None:
        """Drop the audio captured while the gain was not yet verified."""
        give_up_at = self._deps.now() + DRAIN_LIMIT_S
        try:
            while stream.read(0):
                if self._deps.now() >= give_up_at:
                    message = "audio from before the gain was verified kept arriving"
                    return self._stop() or _End("error", "interrupted", message)
        except (SourceError, OSError) as error:
            return self._fault(error)
        return None

    def _loop(self, stream: Stream) -> _End:
        self._armed_at = self._deps.now()
        while (end := self._pass(stream)) is None:
            pass
        return end

    def _pass(self, stream: Stream) -> _End | None:
        if end := self._stop():
            return end
        try:
            chunk = stream.read(READ_TIMEOUT_S)
            moved = bool(chunk) and stream.current_identity() != stream.identity
        except (SourceError, OSError) as error:
            return self._fault(error)
        if moved:
            message = "the audio stream moved away from the player"
            return _End("moved", "moved", message)
        self._take_in(chunk)
        return self._deadline()

    def _stop(self) -> _End | None:
        reason = self._deps.stop_requested()
        if reason is None:
            return None
        if reason == "terminated":
            return _End(reason, "interrupted", "the recording was terminated")
        return _End(reason)

    def _fault(self, error: Exception) -> _End:
        # A stop signal can also take down the capture process, which then looks
        # like a fault. A stop that has been asked for is the real reason.
        if end := self._stop():
            return end
        if isinstance(error, StreamLost):
            message = f"the player's audio stream was lost: {error}"
            return _End("disconnect", "disconnected", message)
        return _End("error", "interrupted", f"capture failed: {error}")

    def _take_in(self, chunk: bytes) -> None:
        """Store a pass's audio (possibly none) and run the checks on it."""
        before_s = self._seconds
        if self._first_audio_at is None and self._deps.play_confirmed():
            self._monitor.confirm_play()
        if chunk and self._writer is None:
            self._open_segment()
        if self._writer is not None:
            self._append(chunk)  # even when empty: a due sync still happens
        frames = to_frames(chunk)
        self._frames += len(frames)
        for notice in self._monitor.feed(frames):
            self._note(notice)
        if self._first_audio_at is None and self._monitor.has_first_audio:
            self._first_audio_at = self._deps.now()
            # Only from here: the wait before play is not the start of the tape.
            self._detector = RepeatDetector(self._repeat)
            self._detector_start_s = before_s
        self._check_repeat(frames)
        if chunk:
            _tell(self._deps.show, self._seconds, peak_db(frames))

    def _open_segment(self) -> None:
        name = segment_name(1)
        self._writer = WavWriter(
            self._take_dir / name,
            self._deps.now,
            self._limits.flush_s,
            self._deps.fsync,
            self._deps.write,
        )
        segments = (*self._record.segments, Segment(name, 0, 0.0))
        self._record = replace(self._record, segments=segments)
        self._deps.save(self._take_dir, self._record)

    def _append(self, chunk: bytes) -> None:
        try:
            self._writer.append(chunk)
        except UnsyncedError as error:
            # The chunk is in the file, so capture goes on and it is not repeated.
            if not self._unsynced:
                self._unsynced = True
                message = (
                    f"audio could not be synced to disk ({error}); recording goes "
                    "on, but this take will not be marked complete"
                )
                self._note(Notice("interrupted", self._seconds, message))

    def _check_repeat(self, frames) -> None:
        if self._detector is None:
            return
        notice = self._detector.feed(frames)
        if notice:
            at_s = notice.at_s + self._detector_start_s
            self._note(replace(notice, at_s=at_s))

    def _deadline(self) -> _End | None:
        now = self._deps.now()
        if self._first_audio_at is None:
            if now - self._armed_at < self._limits.startup_s:
                return None
            message = "no audio arrived before the startup deadline"
            return _End("startup_timeout", "startup_timeout", message)
        if now - self._first_audio_at < self._cap_s:
            return None
        return _End("cap", "cap_reached", "the capture time limit was reached")

    def _note(self, notice: Notice) -> None:
        self._record = add_notice(self._record, notice)
        try:
            self._deps.save(self._take_dir, self._record)
        finally:
            _tell(self._deps.notify, notice)  # also when it could not be saved

    def _close_segment(self) -> None:
        """Make the segment durable and record its length."""
        if self._writer is None:
            return
        frames = self._writer.close()
        *earlier, last = self._record.segments
        segments = (*earlier, replace(last, frames=frames))
        self._record = replace(self._record, segments=segments)

    def _finished(self, reason: str) -> TakeRecord:
        done = finish(self._record, reason)
        has_audio = any(segment.frames for segment in done.segments)
        if has_audio and not self._unsynced:
            return done
        return replace(done, status="interrupted")

    def _finalise(self, end: _End) -> TakeRecord:
        """Close the audio, then save how the take ended."""
        notices = []
        if end.kind is not None:
            notices.append(Notice(end.kind, self._seconds, end.message))
        try:
            self._close_segment()
        except OSError as error:
            # Left as "recording", so that the next start recovers it.
            message = f"the audio could not be finished on disk: {error}"
            notices.append(Notice("interrupted", self._seconds, message))
            record = self._record
        else:
            record = self._finished(end.reason)
        for notice in notices:
            record = add_notice(record, notice)
        try:
            self._deps.save(self._take_dir, record)
        finally:
            for notice in notices:
                _tell(self._deps.notify, notice)
        return record

    def _release(self, stream: Stream | None) -> None:
        """Let go of the file and the stream, however the take ended."""
        if self._writer is not None:
            try:
                self._writer.close()  # does nothing if already closed
            except OSError as error:
                logger.warning("the segment is left for recovery: %s", error)
        if stream is not None:
            _close_stream(stream)


def run_take(
    take_dir: Path,
    record: TakeRecord,
    identity: Identity,
    cap_s: float,
    deps: Deps,
    limits: Limits,
    repeat: RepeatParams = DEFAULT_REPEAT,
) -> TakeRecord:
    """Capture into a new take until it ends, and return its saved record.

    ``record`` is the take as created: ``recording``, no segments, and the gain
    to set (None leaves the mixer alone). ``cap_s`` counts from the first audio.

    The take is ``complete`` only if it has audio, that audio is durably on disk,
    and the owner or the cap ended it. It stays ``recording``, for recovery, if
    its segment cannot be finished. An OSError from the last save is raised.
    """
    return _Capture(take_dir, record, cap_s, deps, limits, repeat).run(identity)
