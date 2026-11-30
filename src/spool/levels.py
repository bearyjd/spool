"""Measurements on 16-bit stereo audio.

Levels are in dBFS. Integer samples are 16-bit; floating-point samples are
fractions of full scale.
"""

from bisect import bisect_left, bisect_right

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


class _Lows:
    """The values that nothing since has gone below, in the order they came.

    Audio is added a stretch at a time, and a flat run is a stretch of one value.
    A stretch stays while all later ones are as high or higher, so ``at`` and
    ``values`` both rise. Given samples negated, it keeps the highs instead.
    """

    def __init__(self, size: int) -> None:
        self._size = size  # the most runs that are ever asked for
        self.at: list[int] = []  # where each stretch starts
        self.values: list[int] = []  # its lowest sample
        # Newest first: where the latest runs at that same value start.
        self._runs: list[tuple[int, ...]] = []
        # [n - 1]: where the latest n runs at one value start, here or further
        # back, taking the value for which that is latest; -1 if there is none.
        self._latest: list[tuple[int, ...]] = []

    def add(self, at: int, value: int, is_run: bool) -> None:
        while self.values and self.values[-1] > value:
            for stack in (self.at, self.values, self._runs, self._latest):
                stack.pop()
        same = bool(self.values) and self.values[-1] == value
        runs = self._runs[-1] if same else ()
        if is_run:
            runs = (at, *runs[: self._size - 1])
        below = self._latest[-1] if self._latest else (-1,) * self._size
        self.at.append(at)
        self.values.append(value)
        self._runs.append(runs)
        self._latest.append((*runs, *below[len(runs) :]))

    def own_runs_start(self, count: int) -> int:
        """Where the latest ``count`` runs at the newest value start, or -1."""
        runs = self._runs[-1]
        return runs[count - 1] if len(runs) >= count else -1

    def runs_start(self, count: int, ceiling: int) -> int:
        """The latest start of ``count`` runs at one value up to ``ceiling``, or -1."""
        index = bisect_right(self.values, ceiling) - 1
        return self._latest[index][count - 1] if index >= 0 else -1

    def lowest_since(self, at: int) -> int:
        """The lowest sample from the run that starts at ``at`` onwards."""
        return self.values[bisect_left(self.at, at)]

    def last_below(self, value: int) -> int:
        """Where the latest stretch with a sample below ``value`` starts, or -1."""
        index = bisect_left(self.values, value) - 1
        return self.at[index] if index >= 0 else -1


def _ends_a_group(same: _Lows, other: _Lows, limits: Limits) -> bool:
    """Whether the newest run is the last of a group, at the extreme ``same`` keeps.

    ``other`` keeps the opposite extreme. The group is the latest ``mine`` runs at
    the newest run's value, and the rest at one value at the other extreme. Taking
    the latest makes the span as short as it can be, which hides the fewest runs.
    """
    start, value = same.at[-1], same.values[-1]
    beyond = same.last_below(value)  # no group may reach back to this
    for mine in range(1, limits.flat_runs + 1):
        first = same.own_runs_start(mine)
        if first < 0:
            return False
        if theirs := limits.flat_runs - mine:
            # Below -value: the newest run itself is not at the other extreme.
            ceiling = min(other.lowest_since(first), -value - 1)
            second = other.runs_start(theirs, ceiling)
            if second <= beyond:
                continue
            first = min(first, second)
        if start - first <= round(limits.flat_window_s * RATE):
            return True
    return False


def _between(samples: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> list:
    """The ``(start, lowest, highest)`` of what lies before each run but the first.

    It is None where a run follows straight on the one before.
    """
    bounds = np.column_stack((ends[:-1], starts[1:])).ravel()
    lows = np.minimum.reduceat(samples, bounds)[::2].tolist()
    highs = np.maximum.reduceat(samples, bounds)[::2].tolist()
    gaps = zip(ends[:-1].tolist(), starts[1:].tolist(), lows, highs, strict=True)
    return [None, *((a, low, high) if a < b else None for a, b, low, high in gaps)]


def _channel_flat_end(samples: np.ndarray, limits: Limits, cut: bool) -> int:
    starts, ends, values = _loud_flat_runs(samples, limits)
    if cut:  # a run at the very start may have begun at any time before it
        starts, ends, values = (part[starts > 0] for part in (starts, ends, values))
    if len(starts) < limits.flat_runs:
        return 0
    lows, highs = _Lows(limits.flat_runs), _Lows(limits.flat_runs)
    found = 0
    for gap, start, end, value in zip(
        _between(samples, starts, ends),
        starts.tolist(),
        ends.tolist(),
        values.tolist(),
        strict=True,
    ):
        if gap:
            lows.add(gap[0], gap[1], False)
            highs.add(gap[0], -gap[2], False)
        lows.add(start, value, True)
        highs.add(start, -value, True)
        if _ends_a_group(highs, lows, limits) or _ends_a_group(lows, highs, limits):
            found = end
    return found


def flat_top_end(
    frames: np.ndarray, limits: Limits = DEFAULT_LIMITS, *, cut: bool = False
) -> int:
    """Where the last flat-topped stretch in ``frames`` ends; 0 if there is none.

    That is ``flat_runs`` stretches of ``flat_run`` identical samples, starting
    within ``flat_window_s`` of each other, each at the highest or lowest value
    its channel holds from the start of the first to the end of the last. A
    louder sample before or after that span hides nothing. ``cut`` says that
    earlier audio was dropped from ``frames``, so a run at their start began at
    an unknown time and is not counted.
    """
    if not len(frames):
        return 0
    return max(
        _channel_flat_end(frames[:, channel], limits, cut)
        for channel in range(frames.shape[1])
    )


def flat_history_frames(limits: Limits) -> int:
    """How much audio a check must see so that checks ``block_s`` apart miss nothing.

    That is a window, the audio new since the check before, and one run more, so
    that the first run of a group is still whole when its last one is complete.
    """
    return round((limits.flat_window_s + limits.block_s) * RATE) + limits.flat_run


def flat_topped(frames: np.ndarray, limits: Limits = DEFAULT_LIMITS) -> bool:
    """Whether either channel is clipped flat, possibly below full scale.

    ``frames`` may be of any length; see ``flat_top_end`` for what counts.
    """
    return flat_top_end(frames, limits) > 0
