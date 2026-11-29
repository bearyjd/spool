"""Measurements on 16-bit stereo audio.

Levels are in dBFS. Integer samples are 16-bit; floating-point samples are
fractions of full scale.
"""

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from spool.limits import BYTES_PER_FRAME, CHANNELS, RATE, Limits

FULL_SCALE = 32768  # the amplitude of 0 dBFS
CLIPPED_SAMPLE = 32767  # a sample this far from zero, either way, is clipped
SILENT_DB = -120.0  # what exact silence measures, so that records stay finite
FILTER_ORDER = 2
DEFAULT_LIMITS = Limits()


def to_frames(pcm: bytes) -> np.ndarray:
    """Raw little-endian PCM as int16 of shape ``(n, 2)``, without copying."""
    if len(pcm) % BYTES_PER_FRAME:
        raise ValueError(f"{len(pcm)} bytes are not a whole number of frames")
    return np.frombuffer(pcm, dtype="<i2").reshape(-1, CHANNELS)


class HighPass:
    """A high-pass filter over consecutive float blocks, carrying its state.

    It starts as if the first sample had always been there, so a constant offset
    causes no start-up transient.
    """

    def __init__(self, freq_hz: float, rate: int = RATE) -> None:
        self._sos = butter(FILTER_ORDER, freq_hz, "highpass", fs=rate, output="sos")
        self._state: np.ndarray | None = None

    def __call__(self, block: np.ndarray) -> np.ndarray:
        """Filter along the first axis; every block must have the same channels."""
        if not len(block):
            return np.zeros_like(block, dtype=np.float64)
        if self._state is None:
            channel_axes = (1,) * (block.ndim - 1)
            settled = sosfilt_zi(self._sos)
            self._state = settled.reshape(*settled.shape, *channel_axes) * block[0]
        filtered, self._state = sosfilt(self._sos, block, axis=0, zi=self._state)
        return filtered


def _db(amplitude: float) -> float:
    if amplitude <= 0:
        return SILENT_DB
    return max(SILENT_DB, float(20 * np.log10(amplitude)))


def rms_db(x: np.ndarray) -> float:
    """The RMS level of all the samples in ``x``."""
    samples = np.asarray(x)
    if not samples.size:
        return SILENT_DB
    scale = FULL_SCALE if np.issubdtype(samples.dtype, np.integer) else 1
    fractions = samples.astype(np.float64) / scale
    return _db(float(np.sqrt(np.mean(np.square(fractions)))))


def peak_db(frames: np.ndarray) -> float:
    """The highest sample level in int16 ``frames``."""
    if not frames.size:
        return SILENT_DB
    # As Python integers: -32768 has no positive int16.
    peak = max(int(frames.max()), -int(frames.min()))
    return _db(peak / FULL_SCALE)


def has_full_scale(frames: np.ndarray) -> bool:
    return bool(np.any(frames >= CLIPPED_SAMPLE) or np.any(frames <= -CLIPPED_SAMPLE))


def _count_runs(mask: np.ndarray, length: int) -> int:
    """How many unbroken stretches of at least ``length`` the mask holds."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return int(np.count_nonzero(edges[1::2] - edges[::2] >= length))


def _channel_is_flat(samples: np.ndarray, limits: Limits) -> bool:
    floor = FULL_SCALE * 10 ** (limits.flat_peak_db / 20)
    extremes = {int(samples.max()), int(samples.min())}
    runs = sum(
        _count_runs(samples == extreme, limits.flat_run)
        for extreme in extremes
        if abs(extreme) >= floor
    )
    return runs >= limits.flat_runs


def _windows(frames: np.ndarray, limits: Limits) -> list[np.ndarray]:
    """Overlapping windows covering ``frames``, one block apart and to its end."""
    size = round(limits.flat_window_s * RATE)
    last = max(len(frames) - size, 0)
    starts = {*range(0, last + 1, round(limits.block_s * RATE)), last}
    return [frames[start : start + size] for start in sorted(starts)]


def flat_topped(frames: np.ndarray, limits: Limits = DEFAULT_LIMITS) -> bool:
    """Whether either channel is clipped flat, possibly below full scale.

    That is ``flat_runs`` stretches of ``flat_run`` identical samples at the
    highest or lowest value of a window ``flat_window_s`` long.
    """
    if not len(frames):
        return False
    return any(
        _channel_is_flat(window[:, channel], limits)
        for window in _windows(frames, limits)
        for channel in range(window.shape[1])
    )
