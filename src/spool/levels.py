"""Measurements on 16-bit stereo audio.

Levels are in dBFS. Integer samples are 16-bit; floating-point samples are
fractions of full scale.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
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


def _loud_flat_runs(
    samples: np.ndarray, limits: Limits
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starts, ends and values of the flat stretches loud enough to be clipping.

    Each is at least ``flat_run`` identical samples at ``flat_peak_db`` or above.
    """
    changes = np.flatnonzero(samples[1:] != samples[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(samples)]))
    values = samples[starts].astype(np.int32)  # -32768 has no positive int16
    floor = FULL_SCALE * 10 ** (limits.flat_peak_db / 20)
    kept = (ends - starts >= limits.flat_run) & (np.abs(values) >= floor)
    return starts[kept], ends[kept], values[kept]


def _channel_flat_end(samples: np.ndarray, limits: Limits) -> int:
    starts, ends, values = _loud_flat_runs(samples, limits)
    if len(starts) < limits.flat_runs:
        return 0
    size = round(limits.flat_window_s * RATE) + limits.flat_run
    done = starts + limits.flat_run - 1  # the sample that makes each long enough
    # The extremes of the window that closes on each sample.
    closing = {"size": size, "origin": (size - 1) // 2, "mode": "nearest"}
    highest = maximum_filter1d(samples, **closing)[done]
    lowest = minimum_filter1d(samples, **closing)[done]
    # Newest first: the first run found to complete a group is the last that does.
    for last in np.flatnonzero((values == highest) | (values == lowest))[::-1]:
        seen = values[: last + 1]
        inside = ends[: last + 1] > done[last] - size + limits.flat_run
        at_extreme = (seen == highest[last]) | (seen == lowest[last])
        if np.count_nonzero(inside & at_extreme) >= limits.flat_runs:
            return int(ends[last])
    return 0


def flat_top_end(frames: np.ndarray, limits: Limits = DEFAULT_LIMITS) -> int:
    """Where the last flat-topped stretch in ``frames`` ends; 0 if there is none.

    That is ``flat_runs`` stretches of ``flat_run`` identical samples, starting
    within ``flat_window_s`` of each other, each at the highest or lowest value
    its channel holds in the window that closes as the last of them has become
    long enough. A louder sample after that, or further back, hides nothing.
    Pass at most ``flat_history_frames``: the history only joins up the blocks.
    """
    if not len(frames):
        return 0
    return max(
        _channel_flat_end(frames[:, channel], limits)
        for channel in range(frames.shape[1])
    )


def flat_history_frames(limits: Limits) -> int:
    """How much audio a check must see so that checks ``block_s`` apart miss nothing.

    That is a window, the audio new since the check before, and one run more, so
    that the first run of a group is still whole when its last one is complete.
    """
    return round((limits.flat_window_s + limits.block_s) * RATE) + limits.flat_run


def _windows(frames: np.ndarray, limits: Limits) -> list[np.ndarray]:
    """Overlapping windows covering ``frames``, one block apart and to its end."""
    size = flat_history_frames(limits)
    last = max(len(frames) - size, 0)
    starts = {*range(0, last + 1, round(limits.block_s * RATE)), last}
    return [frames[start : start + size] for start in sorted(starts)]


def flat_topped(frames: np.ndarray, limits: Limits = DEFAULT_LIMITS) -> bool:
    """Whether either channel is clipped flat, possibly below full scale.

    Audio of any length is checked a window at a time; see ``flat_top_end``.
    """
    return any(flat_top_end(window, limits) for window in _windows(frames, limits))
