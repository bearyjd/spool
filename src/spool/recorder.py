"""One take: capture from the player until a stop rule or a fault ends it.

The take may start anywhere on the tape. Silence and repeats only alert. After a
disconnect, a stall or a moved stream the same player is waited for, and capture
resumes into a new segment. A full disk ends the take. A sleep of the computer is
noted and flags the take.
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
    Space,
    Watch,
    arm,
    busy,
    check_space,
    check_stream,
    close_stream,
    fault_for,
    final_checks,
    free_reserve,
    hold_reserve,
    is_disk_full,
    moved,
    open_failed,
    stalled,
    unexpected,
    wait_for_player,
)
from spool.levels import peak_db, to_frames
from spool.limits import BYTES_PER_FRAME, RATE, Limits
from spool.monitor import Monitor
from spool.notice import Notice
from spool.repeat import RepeatDetector, RepeatParams
from spool.take import (
    Segment,
    TakeRecord,
    add_flag,
    add_notice,
    finish,
    load_take,
    save_take,
    segment_name,
)
from spool.wav import UnsyncedError, WavWriter

DEFAULT_REPEAT = RepeatParams()

STARTUP_END = End(
    "startup_timeout",
    "startup_timeout",
    "no audio arrived before the startup deadline",
)
CAP_END = End("cap", "cap_reached", "the capture time limit was reached")
# Ends that are not a fault: audio should have been arriving right up to them.
STOP_ENDS = ("owner", "terminated", "cap", "startup_timeout", "disk_full")
EXIT_END = End("terminated", "interrupted", "the recording was terminated")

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
    # A clock that also runs while the computer sleeps, unlike ``now``. It only
    # measures sleep; None measures none.
    boot: Callable[[], float] | None = None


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
        self._sync_failure: str | None = None  # why the segment did not close
        self._full: End | None = None  # set once a close or a save met a full disk
        self._unsaved = False  # a failed save has been reported
        self._space = Space()
        self._boot_lead_s = self._boot_lead()  # when sleep was last counted
        self._slept_s = 0.0  # slept since the latest segment was opened

    @property
    def _seconds(self) -> float:
        return self._frames / RATE

    def run(self, identity: Identity) -> TakeRecord:
        try:
            try:
                end = self._attempt(identity)
            except Exception as error:  # noqa: BLE001 - the take must still end
                end = unexpected(error)
            except BaseException:  # the process is being told to exit
                self._finalise(EXIT_END)
                raise
            return self._finalise(end)
        finally:
            self._release()

    def _attempt(self, identity: Identity) -> End:
        """Capture until something ends it, expected failures included."""
        try:
            hold_reserve(self._take_dir, self._limits.reserve_bytes)
            return self._capture(identity)
        except SourceError as error:
            return self._fault(error)
        except OSError as error:  # of the disk: a stop does not explain it away
            return fault_for(error)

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
        self._check_sleep()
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
            return self._moved()
        self._take_in(chunk, read_at, read_at - asked_at)
        end = self._deadline() or self._check_space() or self._check_open()
        # A full disk that a save has met, in any of the above, comes first.
        return self._full or end or self._stall(chunk)

    def _stop(self) -> End | None:
        reason = self._deps.stop_requested()
        if reason is None:
            return None
        if reason == "terminated":
            return End(reason, "interrupted", "the recording was terminated")
        return End(reason)

    def _moved(self) -> End:
        """How audio from elsewhere ends capture. None of it is kept.

        A stop that has been asked for wins; the owner's is told of the move.
        """
        stop = self._stop()
        message = "the audio stream moved away from the player"
        if stop is None:
            return moved(message)
        if stop.reason != "owner":
            return stop
        message = f"{message} as the recording was stopped; that audio was not saved"
        return replace(stop, kind="moved", message=message)

    def _fault(self, error: Exception) -> End:
        # A stop signal can also take down the capture process, which then looks
        # like a fault. A stop that has been asked for is the real reason.
        return self._stop() or fault_for(error)

    def _recover(self, identity: Identity, fault: End) -> End | None:
        """Close the segment, alert and wait. None once capture has resumed."""
        self._check_sleep()  # first: a sleep may be what lost the stream
        if self._armed_at is None:  # the first arming failed
            self._armed_at = self._deps.now()
        try:
            self._close_segment()
        except OSError as error:
            # No resuming on a disk that fails, and a later sync that works does
            # not prove the audio is on it. Finishing tries again and reports.
            self._close_failed(error)
            return replace(fault, recoverable=False)
        checks = self._end_checks()
        self._drop_stream()
        for notice in (*checks, Notice(fault.kind, self._seconds, fault.message)):
            self._note(notice)
        if self._full:  # no waiting: nothing more could be stored
            return End(fault.reason)
        since, length, _ = self._time_limit()
        reconnect_by = self._deps.now() + self._limits.reconnect_s
        overruns: list[int] = []  # of each reopened stream, as armed
        refusals: list[str | None] = [None]  # why a found player was not recorded
        found = wait_for_player(
            identity,
            self._record.gain_db,
            self._deps,
            self._limits,
            min(reconnect_by, since + length),
            overruns.append,
            refusals.append,
            self._check_sleep,
        )
        if found is None:
            return self._gave_up(fault.reason, refusals[-1])
        self._resume(*found, overruns[-1])
        return None

    def _gave_up(self, reason: str, refusal: str | None) -> End:
        """How a wait without result ends the take: for the fault's ``reason``.

        ``refusal`` says why the player, if found by the last try, could not be
        recorded.
        """
        if self._stop():
            return End(reason)
        since, length, expired = self._time_limit()
        if self._deps.now() >= since + length:
            return replace(expired, reason=reason)
        within = f"within {self._limits.reconnect_s:g} s"
        if refusal is None:
            cause = f"the player did not come back {within}"
        else:
            cause = f"the player was found but could not be recorded again {within}"
            cause = f"{cause}: {refusal}"
        return End(reason, "interrupted", f"{cause}; the recording has ended")

    def _resume(self, stream: Stream, chunk: bytes, overruns: int) -> None:
        read_at = self._deps.now()
        self._stream = stream
        self._adopt(overruns)
        # Before the new segment and its gap, and only once the stream is held,
        # so that it is closed if the note cannot be saved.
        self._check_sleep()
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
        # Time asleep is added: the clock that stamps the audio did not run.
        slept, self._slept_s = self._slept_s, 0.0
        gap = max(0.0, audio_from - self._accepted_at) + slept if earlier else 0.0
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
            # The chunk is in the file, so it is never appended again.
            reported, self._unsynced = self._unsynced, True
            if is_disk_full(error):
                raise
            if not reported:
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

    def _boot_lead(self) -> float:
        """How far the boot clock is ahead: only it runs while the computer sleeps."""
        if self._deps.boot is None:
            return 0.0
        # Read in this order, a delay between the two never looks like a sleep.
        return self._deps.boot() - self._deps.now()

    def _sleep_notices(self) -> tuple[Notice, ...]:
        """The notice of a sleep since the last one counted, if there was one."""
        lead = self._boot_lead()
        slept = lead - self._boot_lead_s
        if slept <= self._limits.sleep_tolerance_s:
            return ()
        self._boot_lead_s = lead
        self._slept_s += slept
        message = (
            f"the computer slept for about {slept:.0f} s; audio from that time "
            "may be missing"
        )
        return (Notice("dropout", self._seconds, message),)

    def _check_sleep(self) -> None:
        for notice in self._sleep_notices():
            self._note(notice)

    def _check_space(self) -> End | None:
        """Check the free disk space, if that is due."""
        self._space, notices, end = check_space(
            self._space, self._take_dir, self._deps, self._limits, self._seconds
        )
        for notice in notices:
            self._note(notice)
        return end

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
        return self._stop() or stalled(self._limits.stall_s)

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
        """Keep a notice, save it and send it.

        A save that fails with an OSError loses nothing: the notice stays in the
        record, for the next save.
        """
        self._record = add_notice(self._record, notice)
        failure = None
        try:
            self._deps.save(self._take_dir, self._record)
        except OSError as error:
            failure = error
        finally:
            _tell(self._deps.notify, notice)  # also when it could not be saved
        if failure is not None:
            self._save_failed(failure)

    def _save_failed(self, error: OSError) -> None:
        """A full disk ends the take; anything else is reported, once."""
        logger.warning("the take record could not be saved: %s", error)
        if is_disk_full(error):
            self._full = fault_for(error)
        elif not self._unsaved:
            self._unsaved = True
            message = f"the take record could not be saved ({error}); recording goes on"
            notice = Notice("interrupted", self._seconds, message)
            self._record = add_notice(self._record, notice)  # saved by a later save
            _tell(self._deps.notify, notice)

    def _close_segment(self) -> None:
        """Make the segment durable and record its length."""
        if self._writer is None:
            return
        frames = self._writer.close()
        self._writer = None
        *earlier, last = self._record.segments
        segments = (*earlier, replace(last, frames=frames))
        self._record = replace(self._record, segments=segments)

    def _close_failed(self, error: Exception) -> None:
        """Remember a failed close: the take can no longer end complete."""
        unforeseen = not isinstance(error, OSError)
        logger.warning(
            "the segment could not be closed: %s", error, exc_info=unforeseen
        )
        self._sync_failure = f"the segment could not be synced to disk: {error}"
        if is_disk_full(error):
            self._full = fault_for(error)

    def _finish_audio(self) -> bool:
        """Close the segment, trying twice; False if it stays unfinished."""
        for _ in range(2):
            try:
                self._close_segment()
            except Exception as error:  # noqa: BLE001 - the take must still end
                self._close_failed(error)
            else:
                return True
        return False

    def _finished(self, reason: str) -> TakeRecord:
        done = finish(self._record, reason)
        has_audio = any(segment.frames for segment in done.segments)
        failed = self._unsynced or self._sync_failure or self._full
        if has_audio and not failed:
            return done
        return replace(done, status="interrupted")

    def _check_tail(self) -> tuple[Notice, ...]:
        """The check of the take's last audio, too short to be checked before."""
        try:
            return self._monitor.finish()
        except Exception:  # a bug here must not change how the take ended
            logger.exception("the end of the audio could not be checked")
            return ()

    def _last_sleep(self) -> tuple[Notice, ...]:
        """The notice of a sleep not yet counted when capture ended."""
        try:
            return self._sleep_notices()
        except Exception:  # whatever it is, it must not change how the take ended
            logger.exception("the sleep of the computer could not be measured")
            return ()

    def _final_notices(
        self, end: End, checks: tuple[Notice, ...]
    ) -> tuple[Notice, ...]:
        """The checks at the end, then what is to be said of how it came."""
        said = [] if end.kind is None else [(end.kind, end.message)]
        if self._full and "disk_full" not in (end.reason, end.kind):
            said.append((self._full.kind, self._full.message))
        if self._sync_failure:
            said.append(("interrupted", f"{self._sync_failure}; recording has ended"))
        return (*checks, *(Notice(kind, self._seconds, text) for kind, text in said))

    def _finalise(self, end: End) -> TakeRecord:
        """Close the audio, then save how the take ended."""
        free_reserve(self._take_dir)  # its room is for finishing and saving
        finished = self._finish_audio()
        tail = self._check_tail()
        try:
            checks = self._end_checks(end.reason in STOP_ENDS)
        except Exception as error:  # noqa: BLE001 - the take must still end
            end, checks = unexpected(error), ()
        notices = self._final_notices(end, (*self._last_sleep(), *tail, *checks))
        # Left as "recording" if unfinished, so that the next start recovers it.
        record = self._finished(end.reason) if finished else self._record
        for notice in notices:
            record = add_notice(record, notice)
        if self._monitor.heard_no_programme:
            record = add_flag(record, "no_programme")
        try:
            self._deps.save(self._take_dir, record)
        except Exception as error:  # noqa: BLE001 - whatever it is, try again
            self._announce(notices)
            return self._save_again(record, error)
        self._announce(notices)
        return record

    def _save_again(self, record: TakeRecord, error: Exception) -> TakeRecord:
        """Save once more a final record that could not be saved.

        It no longer says complete. If it cannot be saved now either, that is
        alerted, saying what the record on disk now reads, and raised.
        """
        logger.warning("the take record could not be saved: %s", error)
        kind = "disk_full" if is_disk_full(error) else "interrupted"
        message = f"the take record could not be saved at first: {error}"
        notice = Notice(kind, self._seconds, message)
        if record.status == "complete":
            record = replace(record, status="interrupted")
        record = add_notice(record, notice)
        try:
            self._deps.save(self._take_dir, record)
        except Exception as again:
            message = f"the take could not be saved ({again}); {self._left_on_disk()}"
            self._announce((notice, Notice("interrupted", self._seconds, message)))
            raise
        self._announce((notice,))
        return record

    def _left_on_disk(self) -> str:
        """What can be said of a take whose final record could not be saved.

        A save can fail after the new record is already in place.
        """
        try:
            status = load_take(self._take_dir).status
        except Exception as error:  # noqa: BLE001 - the save's error must be raised
            logger.warning("the take record could not be read back: %s", error)
            return (
                "its audio is kept, but its record cannot be read; check `spool status`"
            )
        if status == "recording":
            return "its audio is kept and will be recovered at the next start"
        return (
            f"its audio is kept, but the record on disk reads {status} and could "
            "not be updated"
        )

    def _announce(self, notices: tuple[Notice, ...]) -> None:
        """Send the notices of a take's end; nothing may stop it ending."""
        for notice in notices:
            try:
                _tell(self._deps.notify, notice)
            except Exception:
                logger.exception("a notice could not be sent: %s", notice.message)

    def _drop_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            close_stream(stream)

    def _release(self) -> None:
        """Let go of the reserve, the file and the stream, however it ended."""
        free_reserve(self._take_dir)
        try:
            if self._writer is not None:
                self._writer.close()  # does nothing if already closed
        except Exception as error:  # whatever it is, the stream must still go
            logger.warning(
                "the segment is left for recovery: %s", error, exc_info=True
            )
        finally:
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

    ``limits.reserve_bytes`` of disk space are held in the take's folder and
    freed to finish it. The take ends for ``disk_full`` when less than
    ``limits.disk_floor_bytes`` are free, or when capture meets ENOSPC. A full
    disk met while a fault is being handled leaves the fault's reason.

    The take is ``complete`` only if it has audio, that audio is durably on disk,
    the owner or the cap ended it, and neither a full disk nor a failed final
    save came in the way. It stays ``recording``, for recovery, if its segment
    cannot be finished.

    An unexpected exception ends the take for ``error``; it is logged, not raised.
    A KeyboardInterrupt or SystemExit is raised after the take is finished as
    ``terminated``. If the final record cannot be saved even on a second try,
    that error is raised and the take stays on disk as last written; it is
    recovered only if that record still says ``recording``.
    """
    return _Capture(take_dir, record, cap_s, deps, limits, repeat).run(identity)
