"""The repeat alert: has the tape started playing again?

An auto-reverse player loops for ever. Every ``every_s`` the latest ``probe_s``
of loudness is compared with the start of the audio. ``confirmations`` matches
in a row, the same distance behind, raise one alert. It never stops a take.

Times count from the first frame fed.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from spool.levels import FULL_SCALE, HighPass, rms_db
from spool.limits import CHANNELS, RATE
from spool.notice import Notice

HIGHPASS_HZ = 100.0
FLOOR_DB = -90.0  # the quietest level a step can have
FLAT_NORM = 1e-9  # a window that varies less than this has no shape to compare


@dataclass(frozen=True)
class RepeatParams:
    """Times are in seconds and ``silent_db`` is in dBFS."""

    step_s: float = 0.25  # one loudness value per step
    probe_s: float = 180.0  # the latest audio, which is looked for
    search_s: float = 900.0  # a match must start this close to the beginning
    earliest_s: float = 1200.0  # no probe that starts before this is compared
    every_s: float = 60.0  # between checks
    threshold: float = 0.70  # the lowest correlation that is a match
    confirmations: int = 3
    offset_tolerance_s: float = 2.0  # between the first match and a later one
    silent_db: float = -55.0  # a probe mostly below this proves nothing

    def steps(self, seconds: float) -> int:
        return round(seconds / self.step_s)


def _correlations(windows: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """The correlation of ``probe`` with each window; flat ones score zero.

    ``einsum`` makes no copy of the windows for the norms and starts no threads.
    """
    shape = probe - probe.mean()
    centred = windows - windows.mean(axis=1, keepdims=True)
    norms = np.sqrt(np.einsum("ij,ij->i", centred, centred))
    probe_norm = np.linalg.norm(shape)
    shaped = (norms > FLAT_NORM) & (probe_norm > FLAT_NORM)
    return np.divide(
        np.einsum("ij,j->i", centred, shape),
        norms * probe_norm,
        out=np.zeros(len(windows)),
        where=shaped,
    )


def match_envelope(levels: Sequence[float], p: RepeatParams) -> tuple[float, int]:
    """The best correlation of the latest probe with the start, and where it is.

    ``levels`` holds one level per step. The second value is the step at which
    the best window starts; no window reaches into the probe. ``(0.0, 0)`` means
    that nothing could be compared.
    """
    size = p.steps(p.probe_s)
    probe_start = len(levels) - size
    candidates = min(p.steps(p.search_s), probe_start - size + 1)
    if probe_start < p.steps(p.earliest_s) or candidates <= 0:
        return 0.0, 0
    probe = np.asarray(levels[probe_start:], dtype=np.float64)
    if np.sort(probe)[size * 9 // 10] < p.silent_db:
        return 0.0, 0  # silence resembles silence
    head = np.asarray(levels[: candidates + size - 1], dtype=np.float64)
    scores = _correlations(sliding_window_view(head, size), probe)
    best = int(np.argmax(scores))
    return float(scores[best]), best


class RepeatDetector:
    """Watches int16 stereo frames and raises the repeat alert at most once."""

    def __init__(self, p: RepeatParams) -> None:
        self._params = p
        self._step_frames = round(p.step_s * RATE)
        self._pending = np.empty((0, CHANNELS), dtype=np.int16)
        self._high_pass = HighPass(HIGHPASS_HZ)
        self._levels: list[float] = []
        self._next_check = p.steps(p.earliest_s) + p.steps(p.probe_s)
        self._lags: tuple[int, ...] = ()  # of the matches in a row, in steps
        self._alerted = False

    def feed(self, frames: np.ndarray) -> Notice | None:
        """Take any number of frames; the notice's ``at_s`` counts the audio fed."""
        if frames.dtype != np.int16 or frames.shape[1:] != (CHANNELS,):
            raise ValueError(
                f"expected int16 frames of shape (n, {CHANNELS}), "
                f"got {frames.dtype} {frames.shape}"
            )
        if self._alerted:
            return None
        # Always a new array: the caller may reuse its buffer.
        audio = np.concatenate((self._pending, frames))
        size = self._step_frames
        whole = len(audio) - len(audio) % size
        self._pending = audio[whole:].copy()
        for start in range(0, whole, size):
            self._levels.append(self._level(audio[start : start + size]))
            if len(self._levels) == self._next_check:
                notice = self._check()
                if notice:
                    return notice
        return None

    def _level(self, block: np.ndarray) -> float:
        """The loudness of one step: mono, high-passed, in dBFS."""
        mono = block.mean(axis=1) / FULL_SCALE
        return max(FLOOR_DB, rms_db(self._high_pass(mono)))

    def _check(self) -> Notice | None:
        p = self._params
        self._next_check += p.steps(p.every_s)
        score, match_start = match_envelope(self._levels, p)
        if score < p.threshold:
            self._lags = ()
            return None
        lag = len(self._levels) - p.steps(p.probe_s) - match_start
        tolerance = p.steps(p.offset_tolerance_s)
        jumped = bool(self._lags) and abs(lag - self._lags[0]) > tolerance
        self._lags = (lag,) if jumped else (*self._lags, lag)
        if len(self._lags) < p.confirmations:
            return None
        self._alerted = True
        at_s = len(self._levels) * self._step_frames / RATE
        message = (
            "the tape has come round to where recording started; "
            "let the side now playing finish before stopping"
        )
        return Notice("repeat", at_s, message)
