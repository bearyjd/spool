"""Setting the input volume before a take, while a loud passage plays.

The audio is measured a window at a time and the volume moved until the highest
raw sample lies between ``Limits.target_low_db`` and ``Limits.target_high_db``
without clipping. A calibration that cannot get there is a failed result, which
says why. One that ends with nothing to hear also puts the volume back.
"""

import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from spool.audio.base import Identity, Mixer, SourceError, Stream, StreamLost
from spool.faults import DRAIN_LIMIT_S, READ_TIMEOUT_S
from spool.levels import (
    FULL_SCALE,
    SILENT_DB,
    HighPass,
    flat_topped,
    has_full_scale,
    peak_db,
    rms_db,
    to_frames,
)
from spool.limits import BYTES_PER_FRAME, RATE, Limits
from spool.monitor import Monitor

SETTLE_S = 0.5  # audio discarded after the volume changes
CLIP_STEP_DB = 3.0  # how far clipping audio lowers the volume
NO_AUDIO = "no audio was heard; check that the tape is playing"


@dataclass(frozen=True)
class CalibrationResult:
    """The outcome, saved whole with the take.

    ``gain_db`` is the volume as last read back, or 0 if it was never read. The
    levels are those of the last whole window, ``SILENT_DB`` if there was none.
    After a failure they may have been measured before the last change.
    """

    ok: bool
    gain_db: float
    peak_db: float
    channel_rms_db: tuple[float, float]
    problems: tuple[str, ...]


_NOTHING = CalibrationResult(False, 0.0, SILENT_DB, (SILENT_DB, SILENT_DB), ())


@dataclass(frozen=True)
class _Window:
    """What one window of audio showed."""

    peak_db: float
    channel_rms_db: tuple[float, float]
    clipped: bool
    silent: bool  # neither channel holds a signal
    lost: tuple[str, ...]  # one problem for each channel with no signal


def _read(stream: Stream, timeout_s: float) -> bytes:
    """Audio that is known to come from the source the stream was opened on."""
    chunk = stream.read(timeout_s)
    if chunk and stream.current_identity() != stream.identity:
        raise SourceError("the audio stream moved to another source")
    return chunk


def _discard_waiting(stream: Stream, now: Callable[[], float]) -> None:
    """Drop the audio captured before now: the volume may have differed."""
    give_up_at = now() + DRAIN_LIMIT_S
    while _read(stream, 0):
        if now() >= give_up_at:
            raise SourceError("audio waiting to be discarded kept arriving")


def _collect(
    stream: Stream, seconds: float, limits: Limits, now: Callable[[], float]
) -> bytes:
    """The next ``seconds`` of audio. Raises StreamLost if it does not come."""
    size = round(seconds * RATE) * BYTES_PER_FRAME
    chunks: list[bytes] = []
    held = 0
    started = heard = now()
    while held < size:
        chunk = _read(stream, READ_TIMEOUT_S)
        if chunk:
            chunks.append(chunk)
            held += len(chunk)
            heard = now()
        elif now() - heard >= limits.stall_s:
            message = f"no audio arrived for {limits.stall_s:g} s"
            raise StreamLost(message, kind="stall")
        # A trickle never stalls, and would take hours to fill a window.
        if held < size and now() - started >= seconds + limits.stall_s:
            raise StreamLost("audio arrived too slowly", kind="stall")
    return b"".join(chunks)[:size]


def _lost_channels(frames: np.ndarray, limits: Limits) -> tuple[str, ...]:
    """The channels that the monitor of a take would report as lost.

    In a window shorter than ``dead_s``, every whole block has to count.
    """
    blocks = len(frames) // round(limits.block_s * RATE)
    dead_s = min(limits.dead_s, blocks * limits.block_s)
    notices = Monitor(replace(limits, dead_s=dead_s)).feed(frames)
    lost = (notice.message for notice in notices if notice.kind == "channel_lost")
    return tuple(dict.fromkeys(lost))  # once each, however often it was lost


def _measure(pcm: bytes, limits: Limits) -> _Window:
    """Peak and clipping on the raw samples, channel levels above the high-pass."""
    frames = to_frames(pcm)
    filtered = HighPass(limits.highpass_hz)(frames / FULL_SCALE)
    levels = (rms_db(filtered[:, 0]), rms_db(filtered[:, 1]))  # left, right
    clipped = has_full_scale(frames) or flat_topped(frames, limits)
    silent = max(levels) < limits.first_audio_db
    lost = _lost_channels(frames, limits)
    return _Window(peak_db(frames), levels, clipped, silent, lost)


def _next_window(
    stream: Stream,
    settle_s: float,
    window_s: float,
    limits: Limits,
    now: Callable[[], float],
) -> _Window:
    """Measure the audio from now on, less the first ``settle_s`` of it."""
    _discard_waiting(stream, now)
    if settle_s:
        _collect(stream, settle_s, limits, now)
    return _measure(_collect(stream, window_s, limits, now), limits)


def _read_gain(mixer: Mixer, identity: Identity) -> float:
    gain = float(mixer.get_db(identity))
    if not math.isfinite(gain):
        raise SourceError(f"the input volume cannot be read: the mixer says {gain}")
    return gain


def _try_read_gain(mixer: Mixer, identity: Identity) -> float | None:
    """The volume, or None for a caller that has already failed and carries on."""
    try:
        return _read_gain(mixer, identity)
    except (SourceError, OSError):
        return None


def _near(found: float, wanted: float, limits: Limits) -> bool:
    return abs(found - wanted) <= limits.gain_tolerance_db


def _level_problem(window: _Window, limits: Limits) -> str | None:
    """Why the volume has to change; None if the level is right."""
    if window.clipped:
        return "the audio is clipping"
    if limits.target_low_db <= window.peak_db <= limits.target_high_db:
        return None
    side = "above" if window.peak_db > limits.target_high_db else "below"
    return f"the audio peaks at {window.peak_db:.1f} dBFS, {side} the target"


def _wanted_gain(
    gain_db: float, window: _Window, bounds: tuple[float, float], limits: Limits
) -> float:
    """The volume to try next, within the range of the control."""
    if window.clipped:
        wanted = gain_db - CLIP_STEP_DB
    else:
        aim = (limits.target_low_db + limits.target_high_db) / 2
        wanted = gain_db + aim - window.peak_db
    low, high = bounds
    return min(max(wanted, low), high)


def _stuck(problem: str, gain_db: float, clipped: bool) -> str:
    message = (
        f"{problem} and the input volume cannot be moved further (now {gain_db:.1f} dB)"
    )
    return f"{message}; it may clip before the volume control" if clipped else message


def _out_of_rounds(problem: str, rounds: int, has_clipped: bool) -> str:
    message = f"{problem} and no round is left of {rounds}"
    if not has_clipped:
        return message
    return f"{message}; having clipped, it may clip before the volume control"


def _change_gain(
    mixer: Mixer, identity: Identity, wanted: float, limits: Limits
) -> tuple[float, str | None]:
    """The volume read back after setting it, and what is wrong with that."""
    mixer.set_db(identity, wanted)
    found = _read_gain(mixer, identity)
    if _near(found, wanted, limits):
        return found, None
    wrong = f"the input volume reads back as {found:.1f} dB, not {wanted:.1f} dB"
    return found, wrong


def _failed(
    result: CalibrationResult, window: _Window, problem: str
) -> CalibrationResult:
    return replace(result, problems=(problem, *window.lost))


def _heard_nothing(
    mixer: Mixer,
    identity: Identity,
    start_db: float,
    result: CalibrationResult,
    failures: tuple[str, ...],
    limits: Limits,
) -> CalibrationResult:
    """Fail a calibration that ended in silence, with the volume as it began.

    Silence raises the volume as far as it goes, which no take should start at.
    The mixer is asked where the volume is: a change that raised may have been
    made, leaving the volume in ``result`` out of date.
    """
    found = _try_read_gain(mixer, identity)
    gain_db, wrong = result.gain_db if found is None else found, None
    if found != start_db:
        try:
            gain_db, wrong = _change_gain(mixer, identity, start_db, limits)
        except (SourceError, OSError) as error:
            after = _try_read_gain(mixer, identity)  # it may have been made too
            gain_db = gain_db if after is None else after
            if after != start_db:
                wrong = f"the input volume could not be put back to {start_db:.1f} dB"
                wrong = f"{wrong}: {error}"
    problems = (NO_AUDIO, *failures, *((wrong,) if wrong else ()))
    return replace(result, ok=False, gain_db=gain_db, problems=problems)


def _rounds(
    stream: Stream,
    mixer: Mixer,
    limits: Limits,
    start: CalibrationResult,
    window_s: float,
    max_rounds: int,
    now: Callable[[], float],
) -> Iterator[tuple[CalibrationResult, _Window]]:
    """Each result after the one at the ``start``, with the last window measured."""
    identity = stream.identity
    bounds = mixer.range_db(identity)
    result, settle_s, has_clipped = start, 0.0, False
    for number in range(1, max_rounds + 1):
        window = _next_window(stream, settle_s, window_s, limits, now)
        levels = window.channel_rms_db
        result = replace(result, peak_db=window.peak_db, channel_rms_db=levels)
        yield result, window
        found = _read_gain(mixer, identity)
        if not _near(found, result.gain_db, limits):
            changed = "the input volume changed during the measurement"
            yield _failed(replace(result, gain_db=found), window, changed), window
            return
        problem = _level_problem(window, limits)
        if problem is None:
            yield replace(result, ok=not window.lost, problems=window.lost), window
            return
        has_clipped = has_clipped or window.clipped
        previous = result.gain_db
        wanted = _wanted_gain(previous, window, bounds, limits)
        if wanted == previous:
            stuck = _stuck(problem, previous, window.clipped)
            yield _failed(result, window, stuck), window
            return
        if number == max_rounds:  # a change now would never be measured
            spent = _out_of_rounds(problem, max_rounds, has_clipped)
            yield _failed(result, window, spent), window
            return
        found, wrong = _change_gain(mixer, identity, wanted, limits)
        result = replace(result, gain_db=found)
        yield result, window
        if wrong is None and found == previous:  # it stops short of its stated range
            wrong = _stuck(problem, found, window.clipped)
        if wrong is not None:
            yield _failed(result, window, wrong), window
            return
        settle_s = SETTLE_S


def calibrate(
    stream: Stream,
    mixer: Mixer,
    limits: Limits,
    window_s: float = 15.0,
    max_rounds: int = 6,
    *,
    now: Callable[[], float] = time.monotonic,
) -> CalibrationResult:
    """Set the volume of the stream's player for the loud passage now playing.

    A moved, lost or stalled stream and a failing mixer give a failed result and
    end the search for a level. However calibration ends, if the last window
    measured held no signal it has failed, and the volume is put back to where it
    began. The caller keeps the stream and closes it.
    """
    if window_s < limits.block_s or max_rounds < 1:
        raise ValueError("calibration needs a block of audio and at least one round")
    identity = stream.identity
    start = result = _NOTHING
    window = None
    failures: tuple[str, ...] = ()
    try:
        start = result = replace(_NOTHING, gain_db=_read_gain(mixer, identity))
        for result, window in _rounds(
            stream, mixer, limits, start, window_s, max_rounds, now
        ):
            pass
    except (SourceError, OSError) as error:
        failures = (f"calibration could not finish: {error}",)
        result = replace(result, problems=failures)
    if window is None or not window.silent:
        return result
    return _heard_nothing(mixer, identity, start.gain_db, result, failures, limits)
