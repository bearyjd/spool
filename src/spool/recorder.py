"""One take: capture from the player until a stop rule or a fault ends it.

The take may start anywhere on the tape. Silence and repeats only alert. After a
disconnect, a stall or a moved stream the same player is waited for, and capture
resumes into a new segment.
"""

import contextlib
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from spool.audio.base import Identity, Mixer, Player, PlayerBusy, SourceError, Stream
from spool.faults import (
    READ_TIMEOUT_S,
    Dropout,
    End,
    Watch,
    arm,
    busy,
    check_stream,
    close_stream,
    fault_for,
    final_checks,
    moved,
    open_failed,
    stalled,
    wait_for_player,
)
from spool.levels import peak_db, to_frames
from spool.limits import BYTES_PER_FRAME, RATE, Limits
from spool.monitor import Monitor
from spool.notice import Notice
from spool.repeat import RepeatDetector, RepeatParams
from spool.take import Segment, TakeRecord, add_notice, finish, save_take, segment_name
from spool.wav import UnsyncedError, WavWriter

DEFAULT_REPEAT = RepeatParams()

STARTUP_END = End(
    "startup_timeout",
    "startup_timeout",
    "no audio arrived before the startup deadline",
)
CAP_END = End("cap", "cap_reached", "the capture time limit was reached")
# Ends that are not a fault: audio should have been arriving right up to them.
STOP_ENDS = ("owner", "terminated", "cap", "startup_timeout")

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
    sleep: Callable[[float], None] = time.sleep


def _tell(output: Callable[..., None], *args: object) -> None:
    # The terminal may be gone (a closed window, a broken pipe). The take goes
    # on: notices are also kept in its record.
    with contextlib.suppress(OSError, ValueError):
        output(*args)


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
        self._stream: Stream | None = None
        self._writer: WavWriter | None = None  # of the open segment
        self._watch: Watch | None = None  # checks on the open stream
        self._dropout: Dropout | None = None  # lost audio in the open segment
        self._frames = 0  # accepted so far; take time is counted in audio
        self._monitor = Monitor(limits)
        self._detector: RepeatDetector | None = None
        self._detector_start_s = 0.0
        self._armed_at: float | None = None  # the startup deadline runs from here
        self._alive_at = 0.0  # when the stream was armed or last delivered
        self._accepted_at = 0.0  # when audio was last accepted
        self._first_audio_at: float | None = None
        self._unsynced = False  # a sync failed, so durability cannot be promised
        self._sync_failure: str | None = None  # why a fault could not be recovered

    @property
    def _seconds(self) -> float:
        return self._frames / RATE

    def run(self, identity: Identity) -> TakeRecord:
        try:
            try:
                end = self._capture(identity)
            except SourceError as error:
                end = self._fault(error)
            except OSError as error:
                end = End("error", "interrupted", f"capture failed: {error}")
            return self._finalise(end)
        finally:
            self._release()

    def _capture(self, identity: Identity) -> End:
        """Record, through any faults the player returns from, until the end."""
        end = self._start(identity)
        while True:
            end = end or self._loop()
            if not end.recoverable:
                return end
            end = self._recover(identity, end)

    def _start(self, identity: Identity) -> End | None:
        """Open and arm the player. No audio is kept before this passes."""
        try:
            # Opened first: a busy player is refused before any mixer call.
            self._stream = self._deps.player.open(identity)
        except PlayerBusy as error:
            return self._stop() or busy(error)  # refused, not waited for
        except (SourceError, OSError) as error:
            return self._stop() or open_failed(error)
        gain = self._record.gain_db
        try:
            end = arm(self._stream, identity, gain, self._deps, self._limits)
            if end is None:
                self._adopt(self._stream.overruns())
        except (SourceError, OSError) as error:
            return self._fault(error)
        if end is None or end.recoverable:
            return end
        return self._stop() or end

    def _adopt(self, overruns: int) -> None:
        """Start watching an armed stream; ``overruns`` is its count after arming."""
        now = self._deps.now()
        if self._armed_at is None:
            self._armed_at = now
        self._alive_at = now
        self._watch = Watch(now, overruns)

    def _loop(self) -> End:
        while (end := self._pass()) is None:
            pass
        return end

    def _pass(self) -> End | None:
        if end := self._stop():
            return end
        stream = self._stream
        try:
            asked_at = self._deps.now()
            chunk = stream.read(READ_TIMEOUT_S)
            read_at = self._deps.now()
            foreign = bool(chunk) and stream.current_identity() != stream.identity
        except (SourceError, OSError) as error:
            return self._fault(error)
        if foreign:
            return moved("the audio stream moved away from the player")
        self._take_in(chunk, read_at, read_at - asked_at)
        return self._deadline() or self._check_open() or self._stall(chunk)

    def _stop(self) -> End | None:
        reason = self._deps.stop_requested()
        if reason is None:
            return None
        if reason == "terminated":
            return End(reason, "interrupted", "the recording was terminated")
        return End(reason)

    def _fault(self, error: Exception) -> End:
        # A stop signal can also take down the capture process, which then looks
        # like a fault. A stop that has been asked for is the real reason.
        return self._stop() or fault_for(error)

    def _recover(self, identity: Identity, fault: End) -> End | None:
        """Close the segment, alert and wait. None once capture has resumed."""
        if self._armed_at is None:  # the first arming failed
            self._armed_at = self._deps.now()
        try:
            self._close_segment()
        except OSError as error:
            # No resuming on a disk that fails, and a later sync that works does
            # not prove the audio is on it. Finishing tries again and reports.
            logger.warning("the segment could not be closed: %s", error)
            self._sync_failure = f"the segment could not be synced to disk: {error}"
            return replace(fault, recoverable=False)
        checks = self._end_checks()
        self._drop_stream()
        for notice in (*checks, Notice(fault.kind, self._seconds, fault.message)):
            self._note(notice)
        since, length, _ = self._time_limit()
        reconnect_by = self._deps.now() + self._limits.reconnect_s
        overruns: list[int] = []  # of each reopened stream, as armed
        found = wait_for_player(
            identity,
            self._record.gain_db,
            self._deps,
            self._limits,
            min(reconnect_by, since + length),
            overruns.append,
        )
        if found is None:
            return self._gave_up(fault.reason)
        self._resume(*found, overruns[-1])
        return None

    def _gave_up(self, reason: str) -> End:
        """How a wait without result ends the take: for the fault's ``reason``."""
        if self._stop():
            return End(reason)
        since, length, expired = self._time_limit()
        if self._deps.now() >= since + length:
            return replace(expired, reason=reason)
        message = (
            f"the player did not come back within {self._limits.reconnect_s:g} s; "
            "the recording has ended"
        )
        return End(reason, "interrupted", message)

    def _resume(self, stream: Stream, chunk: bytes, overruns: int) -> None:
        read_at = self._deps.now()
        self._stream = stream
        self._adopt(overruns)
        message = "the player is back; recording goes on in a new segment"
        self._note(Notice("resumed", self._seconds, message))
        self._take_in(chunk, read_at)

    def _take_in(self, chunk: bytes, read_at: float, waited_s: float = 0.0) -> None:
        """Store a pass's audio (possibly none) and run the checks on it.

        ``waited_s`` is how long its read took; it says nothing of a segment's
        first audio.
        """
        before_s = self._seconds
        if self._first_audio_at is None and self._deps.play_confirmed():
            self._monitor.confirm_play()
        if chunk and self._writer is None:
            self._open_segment(read_at - len(chunk) / BYTES_PER_FRAME / RATE)
        if self._writer is not None:
            self._append(chunk)  # even when empty: a due sync still happens
        frames = to_frames(chunk)
        self._frames += len(frames)
        if chunk:
            self._time_audio(len(frames), read_at, waited_s)
        elif self._dropout is not None:
            self._dropout = self._dropout.empty(read_at)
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

    def _time_audio(self, frames: int, read_at: float, waited_s: float) -> None:
        """Note when audio arrived, and whether the segment keeps up with time."""
        self._alive_at = self._accepted_at = read_at
        if self._dropout is None:  # the segment's first bytes
            self._dropout = Dropout(read_at, read_at)
            return
        self._dropout, notices = self._dropout.accept(
            read_at, waited_s, frames, self._limits, self._seconds
        )
        for notice in notices:
            self._note(notice)

    def _open_segment(self, audio_from: float) -> None:
        """Start a segment whose first audio was captured from ``audio_from`` on."""
        earlier = self._record.segments
        name = segment_name(len(earlier) + 1)
        # The missing stretch. Late reads can make it seem less than nothing.
        gap = max(0.0, audio_from - self._accepted_at) if earlier else 0.0
        self._writer = WavWriter(
            self._take_dir / name,
            self._deps.now,
            self._limits.flush_s,
            self._deps.fsync,
            self._deps.write,
        )
        segments = (*earlier, Segment(name, 0, gap))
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

    def _time_limit(self) -> tuple[float, float, End]:
        """When the running limit began, its length and how it ends the take."""
        if self._first_audio_at is None:
            return self._armed_at, self._limits.startup_s, STARTUP_END
        return self._first_audio_at, self._cap_s, CAP_END

    def _deadline(self) -> End | None:
        since, length, end = self._time_limit()
        return end if self._deps.now() - since >= length else None

    def _check_open(self) -> End | None:
        """Check overruns and gain, if that is due."""
        now = self._deps.now()
        if now - self._watch.checked_at < self._limits.disk_check_s:
            return None
        try:
            self._watch, notices = check_stream(
                replace(self._watch, checked_at=now),
                self._stream,
                self._record.gain_db,
                self._deps,
                self._limits,
                self._seconds,
            )
        except (SourceError, OSError) as error:
            return self._fault(error)
        for notice in notices:
            self._note(notice)
        return None

    def _stall(self, chunk: bytes) -> End | None:
        if chunk or self._deps.now() - self._alive_at < self._limits.stall_s:
            return None
        return stalled(self._limits.stall_s)

    def _end_checks(self, stopped: bool = False) -> tuple[Notice, ...]:
        """The checks due at a segment's end, made once for each segment."""
        dropout, self._dropout = self._dropout, None
        if dropout is None:  # no segment is open
            return ()
        found = final_checks(
            self._watch,
            self._stream,
            self._record.gain_db,
            self._deps,
            self._limits,
            self._seconds,
        )
        return (*found, *dropout.ended(self._limits, self._seconds, stopped))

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
        self._writer = None
        *earlier, last = self._record.segments
        segments = (*earlier, replace(last, frames=frames))
        self._record = replace(self._record, segments=segments)

    def _finished(self, reason: str) -> TakeRecord:
        done = finish(self._record, reason)
        has_audio = any(segment.frames for segment in done.segments)
        if has_audio and not self._unsynced:
            return done
        return replace(done, status="interrupted")

    def _finalise(self, end: End) -> TakeRecord:
        """Close the audio, then save how the take ended."""
        unfinished = None
        try:
            self._close_segment()
        except OSError as error:
            unfinished = f"the audio could not be finished on disk: {error}"
        notices = list(self._end_checks(end.reason in STOP_ENDS))
        if end.kind is not None:
            notices.append(Notice(end.kind, self._seconds, end.message))
        if failure := self._sync_failure or unfinished:
            message = f"{failure}; recording has ended"
            notices.append(Notice("interrupted", self._seconds, message))
        # Left as "recording" if unfinished, so that the next start recovers it.
        record = self._record if unfinished else self._finished(end.reason)
        for notice in notices:
            record = add_notice(record, notice)
        try:
            self._deps.save(self._take_dir, record)
        finally:
            for notice in notices:
                _tell(self._deps.notify, notice)
        return record

    def _drop_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            close_stream(stream)

    def _release(self) -> None:
        """Let go of the file and the stream, however the take ended."""
        if self._writer is not None:
            try:
                self._writer.close()  # does nothing if already closed
            except OSError as error:
                logger.warning("the segment is left for recovery: %s", error)
        self._drop_stream()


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

    A lost, stalled or moved stream closes the segment, and the same player is
    waited for up to ``limits.reconnect_s``, within the cap or startup deadline.
    If it does not record again, or a stop is asked for, the take ends
    interrupted for the fault's reason. A player that is busy at the first open is
    refused at once.

    The take is ``complete`` only if it has audio, that audio is durably on disk,
    and the owner or the cap ended it. It stays ``recording``, for recovery, if
    its segment cannot be finished. An OSError from the last save is raised.
    """
    return _Capture(take_dir, record, cap_s, deps, limits, repeat).run(identity)
