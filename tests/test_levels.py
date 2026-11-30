import itertools
import math

import numpy as np
import pytest
from fakes import tone, zeros

from spool.levels import (
    HighPass,
    flat_top_end,
    flat_topped,
    has_full_scale,
    peak_db,
    rms_db,
    to_frames,
)
from spool.limits import RATE, Limits
from spool.monitor import Monitor

CEILING = round(10 ** (-3.5 / 20) * 32768)


def clipped(db: float, seconds: float = 1.0) -> np.ndarray:
    return np.clip(to_frames(tone(db, seconds)), -CEILING, CEILING)


def with_runs(starts, length: int = 8, value: int = 20000, seconds=1.0, channel=0):
    """Silence with flat runs of ``value`` in one channel at the given seconds."""
    frames = np.zeros((round(seconds * RATE), 2), dtype=np.int16)
    for start in starts:
        first = round(start * RATE)
        frames[first : first + length, channel] = value
    return frames


def monitor_hears_clipping(frames: np.ndarray) -> bool:
    """Whether a take fed ``frames`` reports clipping."""
    return any(notice.kind == "clipping" for notice in Monitor(Limits()).feed(frames))


def calibration_hears_clipping(frames: np.ndarray) -> bool:
    return flat_topped(frames)


BOTH_PATHS = pytest.mark.parametrize(
    "hears", [monitor_hears_clipping, calibration_hears_clipping]
)
# Where in a 0.25 s block a group begins, so that groups straddle block ends.
PHASES = [0.0, 0.05, 0.12, 0.17, 0.2499]


def test_clipped_below_full_scale_is_flat_topped():
    frames = clipped(-2.0)
    assert not has_full_scale(frames)
    assert flat_topped(frames)


@pytest.mark.parametrize("hz", [440.0, 30.0])
def test_clean_sine_is_not_flat_topped(hz):
    assert not flat_topped(to_frames(tone(-3.5, 1.0, hz=hz)))


@pytest.mark.parametrize("sample", [32767, -32767, -32768])
@pytest.mark.parametrize("channel", [0, 1])
def test_full_scale_sample_is_clipping(sample, channel):
    frames = np.zeros((100, 2), dtype=np.int16)
    frames[50, channel] = sample
    assert has_full_scale(frames)


def test_one_step_below_full_scale_is_not_full_scale():
    frames = np.array([[32766, -32766]], dtype=np.int16)
    assert not has_full_scale(frames)
    assert not has_full_scale(frames[:0])


@pytest.mark.parametrize("value", [20000, -20000])
@pytest.mark.parametrize("channel", [0, 1])
def test_three_runs_at_either_extreme_of_either_channel(value, channel):
    frames = with_runs([0.1, 0.4, 0.7], value=value, channel=channel)
    assert flat_topped(frames)


def test_runs_at_both_extremes_are_counted_together():
    frames = with_runs([0.1, 0.4])
    frames[30000:30008, 0] = -20000
    assert flat_topped(frames)


def test_two_runs_are_not_flat_topped():
    assert not flat_topped(with_runs([0.1, 0.4]))


def test_short_runs_are_not_flat_topped():
    assert not flat_topped(with_runs([0.1, 0.4, 0.7], length=7))


def test_runs_away_from_the_extreme_do_not_count():
    frames = with_runs([0.1, 0.4, 0.7])
    frames[round(0.2 * RATE), 0] = 25000
    assert not flat_topped(frames)


def test_flat_runs_below_the_peak_floor_do_not_count():
    assert not flat_topped(with_runs([0.1, 0.4, 0.7], value=8000))
    assert flat_topped(with_runs([0.1, 0.4, 0.7], value=8300))


def test_thresholds_come_from_limits():
    frames = with_runs([0.1, 0.4], length=5, value=5000)
    limits = Limits(flat_run=5, flat_runs=2, flat_peak_db=-20.0)
    assert flat_topped(frames, limits)


def test_constant_level_is_one_run():
    frames = np.full((RATE, 2), 20000, dtype=np.int16)
    assert not flat_topped(frames)
    assert not flat_topped(frames[:0])


def test_long_input_keeps_the_window_between_run_starts():
    assert flat_topped(with_runs([3.6, 3.9, 4.2], seconds=4.4))
    assert not flat_topped(with_runs([0.1, 1.3, 2.5], seconds=3.0))


def test_flats_at_the_very_end_of_long_input_are_found():
    assert flat_topped(with_runs([1.05, 1.07, 1.09], seconds=1.1))


@pytest.mark.parametrize("starts", [(0.2, 0.7, 1.1), (0.24, 0.6, 1.2)])
def test_runs_within_a_window_are_found_across_blocks(starts):
    assert flat_topped(with_runs(starts, seconds=2.0))


@pytest.mark.parametrize("shift", [0, 1, 5999, 11_993, 11_999])
def test_run_starts_up_to_a_window_apart_are_found(shift):
    first = 0.5 + shift / RATE
    last = first + 1.0
    assert flat_topped(with_runs([first, first + 0.5, last], seconds=4.0))
    too_far = last + 1 / RATE
    assert not flat_topped(with_runs([first, first + 0.5, too_far], seconds=4.0))


@pytest.mark.parametrize("value", [20000, -20000])
@pytest.mark.parametrize(
    ("starts", "louder_at"),
    [((1.0, 1.08, 1.16), 0.05), ((0.02, 0.1, 0.18), 1.2)],
    ids=["before", "after"],
)
def test_a_louder_sample_outside_the_window_hides_no_flat_top(starts, louder_at, value):
    frames = with_runs(starts, value=value, seconds=1.25)  # one whole history
    frames[round(louder_at * RATE), 0] = value * 5 // 4
    assert flat_top_end(frames) == round(starts[-1] * RATE) + 8
    assert flat_topped(frames)


@BOTH_PATHS
@pytest.mark.parametrize("value", [20000, -20000])
@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("gap_s", [0.02, 0.1, 0.2])
@pytest.mark.parametrize("side", ["before", "after"])
def test_a_louder_sample_outside_the_span_hides_no_flat_top(
    side, gap_s, phase, value, hears
):
    first = 1.0 + phase
    frames = with_runs([first, first + 0.08, first + 0.16], value=value, seconds=2.0)
    end = first + 0.16 + 8 / RATE
    louder_at = first - gap_s if side == "before" else end + gap_s
    frames[round(louder_at * RATE), 0] = value * 5 // 4
    assert hears(frames)


@pytest.mark.parametrize("offset", [-1, 8])
def test_a_louder_sample_next_to_the_span_hides_no_flat_top(offset):
    frames = with_runs([0.1, 0.2, 0.3])
    edge = 0.1 if offset < 0 else 0.3
    frames[round(edge * RATE) + offset, 0] = 25000
    assert flat_topped(frames)


@BOTH_PATHS
@pytest.mark.parametrize("value", [20000, -20000])
@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("louder_after_s", [0.04, 0.12])
def test_a_louder_sample_inside_the_span_hides_it(louder_after_s, phase, value, hears):
    first = 1.0 + phase
    frames = with_runs([first, first + 0.08, first + 0.16], value=value, seconds=2.0)
    frames[round((first + louder_after_s) * RATE), 0] = value * 5 // 4
    # The silence in the span is the other extreme, so the runs are at neither.
    assert not hears(frames)


def test_the_runs_after_a_louder_sample_can_still_be_a_group():
    frames = with_runs([0.1, 0.2, 0.3, 0.4])
    frames[round(0.15 * RATE), 0] = 25000
    assert flat_top_end(frames) == round(0.4 * RATE) + 8


@BOTH_PATHS
@pytest.mark.parametrize("phase", [*PHASES, 1.0, 1.13])
@pytest.mark.parametrize(("second_s", "joins"), [(0.9, True), (1.1, False)])
def test_a_longer_run_joins_only_if_it_starts_within_the_window(
    second_s, joins, phase, hears
):
    start = 0.1 + phase
    frames = with_runs([start], length=round(0.6 * RATE), seconds=4.0)
    for later in (second_s - 0.1, second_s):
        frames += with_runs([start + later], seconds=4.0)
    assert hears(frames) is joins


def test_a_run_at_the_start_of_cut_audio_has_no_known_start():
    frames = with_runs([0.0, 0.1, 0.2])
    assert flat_top_end(frames)
    assert not flat_top_end(frames, cut=True)


def grouped_end(samples: np.ndarray, limits: Limits, cut: bool) -> int:
    """The rule as it is worded, by trying every group: slow, but plainly right."""
    edges = [0, *(np.flatnonzero(np.diff(samples)) + 1).tolist(), len(samples)]
    floor = 32768 * 10 ** (limits.flat_peak_db / 20)
    runs = [
        (start, end, int(samples[start]))
        for start, end in itertools.pairwise(edges)
        if end - start >= limits.flat_run
        and abs(int(samples[start])) >= floor
        and (start or not cut)
    ]
    window = round(limits.flat_window_s * RATE)
    found = [0]
    for group in itertools.combinations(runs, limits.flat_runs):
        span = samples[group[0][0] : group[-1][1]]
        extremes = (span.max(), span.min())
        near = group[-1][0] - group[0][0] <= window
        if near and all(value in extremes for _, _, value in group):
            found.append(group[-1][1])
    return max(found)


@pytest.mark.parametrize("flat_runs", [1, 2, 3, 4])
def test_flat_tops_agree_with_trying_every_group(flat_runs):
    limits = Limits(flat_run=2, flat_runs=flat_runs, flat_window_s=24 / RATE)
    random = np.random.default_rng(flat_runs)
    found = 0
    for case in range(600):
        # Few levels, so that equal values are common; the small ones are not loud.
        count = int(random.integers(1, 6))
        levels = random.choice(
            [-32768, -12000, -11000, -9000, 0, 100, 9000, 11000, 12000], count + 1
        )
        picked = random.choice(levels, 24)
        samples = np.repeat(picked, random.integers(1, 5, 24)).astype(np.int16)
        frames = np.column_stack((samples, np.zeros_like(samples)))
        cut = bool(case % 2)
        expected = grouped_end(samples, limits, cut)
        assert flat_top_end(frames, limits, cut=cut) == expected, samples.tolist()
        found += bool(expected)
    assert 0 < found


def test_flat_top_end_is_where_the_last_grouped_run_ends():
    frames = with_runs([0.1, 0.3, 0.5, 1.8], seconds=2.0)
    assert flat_top_end(frames) == round(0.5 * RATE) + 8
    assert flat_top_end(with_runs([0.1, 0.3])) == 0


def test_to_frames():
    frames = to_frames(np.array([1, -2, 3, -4], dtype="<i2").tobytes())
    assert frames.dtype == np.int16
    assert frames.tolist() == [[1, -2], [3, -4]]
    assert to_frames(b"").shape == (0, 2)


@pytest.mark.parametrize("length", [1, 2, 3, 6])
def test_to_frames_refuses_a_partial_frame(length):
    with pytest.raises(ValueError, match="whole"):
        to_frames(bytes(length))


def test_rms_of_a_sine_is_3_db_below_its_peak():
    left = to_frames(tone(-6.0, 0.5))[:, 0]
    assert rms_db(left) == pytest.approx(-9.01, abs=0.01)
    assert rms_db(left / 32768) == pytest.approx(rms_db(left))


def test_levels_of_silence_are_a_finite_floor():
    silent = to_frames(zeros(0.1))
    for level in (rms_db(silent), peak_db(silent), rms_db(silent[:0])):
        assert math.isfinite(level)
        assert level <= -120.0
    assert peak_db(silent[:0]) <= -120.0


def test_peak_db():
    assert peak_db(to_frames(tone(-6.0, 0.1))) == pytest.approx(-6.0, abs=0.01)
    most_negative = np.array([[-32768, 0]], dtype=np.int16)
    assert peak_db(most_negative) == pytest.approx(0.0)
    assert rms_db(most_negative[:, 0]) == pytest.approx(0.0)


def test_high_pass_has_no_start_up_transient_on_dc():
    offset = np.full((RATE // 4, 2), 0.1)
    offset[:, 1] = -0.2
    assert np.abs(HighPass(20.0)(offset)).max() < 1e-9
    assert np.abs(HighPass(20.0)(offset[:, 0])).max() < 1e-9


def test_high_pass_carries_its_state_between_blocks():
    signal = to_frames(tone(-6.0, 0.3, hz=50.0)) / 32768
    split = HighPass(20.0)
    pieces = [split(signal[:0]), split(signal[:1000]), split(signal[1000:])]
    assert np.allclose(np.concatenate(pieces), HighPass(20.0)(signal))


def test_high_pass_keeps_audible_sound():
    signal = to_frames(tone(-6.0, 0.5)) / 32768 + 0.1
    filtered = HighPass(20.0)(signal)[RATE // 4 :, 0]
    assert rms_db(filtered) == pytest.approx(-9.01, abs=0.1)
