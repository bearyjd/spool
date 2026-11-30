import time

import numpy as np
import pytest

from spool.limits import CHANNELS, RATE
from spool.repeat import RepeatDetector, RepeatParams, match_envelope

# 120 steps of probe, searched for in the first 400, never before step 600.
MATCH = RepeatParams(probe_s=30, search_s=100, earliest_s=150)
# 10 ms steps: a 40-step probe, checked once per probe length from step 240.
LIVE = RepeatParams(
    step_s=0.01,
    probe_s=0.4,
    search_s=2.0,
    earliest_s=2.0,
    every_s=0.4,
    offset_tolerance_s=0.02,
)
STEP = 480  # frames in one step of LIVE


def envelope(steps: int, seed: int = 1, low: float = -45.0) -> np.ndarray:
    """Random levels in dBFS, spread over 30 dB from ``low``."""
    return np.random.default_rng(seed).uniform(low, low + 30.0, steps)


def planted(steps: int, source: int, probe: int, low: float = -45.0) -> list[float]:
    """Random levels whose last ``probe`` steps repeat those at ``source``."""
    levels = envelope(steps, low=low)
    levels[-probe:] = levels[source : source + probe]
    return levels.tolist()


def noise(steps: int, seed: int = 2, low: float = -45.0) -> np.ndarray:
    """Stereo noise whose loudness changes at random from step to step."""
    rng = np.random.default_rng(seed)
    amplitude = 10 ** (envelope(steps, seed, low) / 20) * 32767
    samples = rng.uniform(-1.0, 1.0, (steps, STEP)) * amplitude[:, None]
    mono = samples.reshape(-1).astype(np.int16)
    return np.column_stack((mono, mono))


def cut(audio: np.ndarray, first: int, end: int) -> np.ndarray:
    """The steps ``first`` to ``end`` of ``audio``."""
    return audio[first * STEP : end * STEP]


def alerts(*pieces: np.ndarray, size: int = STEP * 7) -> list:
    """Every notice from the joined pieces, fed ``size`` frames at a time."""
    detector = RepeatDetector(LIVE)
    audio = np.concatenate(pieces)
    found = (detector.feed(audio[at : at + size]) for at in range(0, len(audio), size))
    return [notice for notice in found if notice]


TAPE = noise(200)  # two seconds: the whole of the search range


def test_default_parameters():
    p = RepeatParams()
    assert (p.step_s, p.probe_s, p.search_s, p.earliest_s) == (0.25, 180, 900, 1200)
    assert (p.every_s, p.threshold, p.confirmations) == (60, 0.70, 3)
    assert (p.offset_tolerance_s, p.silent_db) == (2.0, -55.0)


def test_repeat_of_start_scores_high_at_right_offset():
    score, start = match_envelope(planted(800, source=50, probe=120), MATCH)
    assert score == pytest.approx(1.0)
    assert start == 50
    assert (type(score), type(start)) == (float, int)


def test_noisy_repeat_still_scores_high():
    levels = np.array(planted(800, source=50, probe=120))
    levels[-120:] += np.random.default_rng(9).normal(0.0, 2.0, 120)
    score, start = match_envelope(levels.tolist(), MATCH)
    assert score > 0.9
    assert start == 50


def test_unrelated_audio_scores_below_threshold():
    score, _ = match_envelope(envelope(800).tolist(), MATCH)
    assert score < MATCH.threshold


def test_silence_never_matches():
    levels = planted(800, source=50, probe=120, low=-88.0)
    assert match_envelope(levels, MATCH) == (0.0, 0)


def test_flat_audio_scores_nothing():
    score, _ = match_envelope([-23.456] * 800, MATCH)
    assert score == 0.0


def test_flat_stretches_at_the_start_do_not_hide_a_match():
    levels = np.array(planted(800, source=200, probe=120))
    levels[:160] = -90.0
    assert match_envelope(levels.tolist(), MATCH) == (pytest.approx(1.0), 200)


def test_no_comparison_before_the_earliest_probe_start():
    assert match_envelope(planted(719, source=50, probe=120), MATCH) == (0.0, 0)
    assert match_envelope(planted(720, source=50, probe=120), MATCH)[1] == 50
    assert match_envelope([], MATCH) == (0.0, 0)


def test_only_starts_within_the_search_range_are_compared():
    inside = match_envelope(planted(800, source=399, probe=120), MATCH)
    assert inside == (pytest.approx(1.0), 399)
    score, start = match_envelope(planted(800, source=400, probe=120), MATCH)
    assert score < MATCH.threshold
    assert start < 400


def test_a_candidate_window_never_overlaps_the_probe():
    p = RepeatParams(probe_s=30, search_s=1000, earliest_s=0)
    # A slow drift: a window one step before the probe would score about 0.99.
    walk = np.random.default_rng(3).normal(0.0, 1.0, 300).cumsum() - 30.0
    walk += 20.0 - walk[-120:].min()  # keep it audible
    _, start = match_envelope((walk - walk.max() - 5.0).tolist(), p)
    assert start + 120 <= 300 - 120
    # Room for exactly one window, then for none.
    assert match_envelope(planted(240, source=0, probe=120), p)[1] == 0
    assert match_envelope(planted(239, source=0, probe=100), p) == (0.0, 0)


def test_full_size_match_takes_under_200_ms():
    p = RepeatParams()
    levels = planted(32_400, source=600, probe=720)  # a 135 minute take
    match_envelope(levels, p)  # the first call also pays for numpy's set-up
    took = []
    for _ in range(3):  # the fastest run: other programs can only slow one down
        began = time.perf_counter()
        score, start = match_envelope(levels, p)
        took.append(time.perf_counter() - began)
    assert min(took) < 0.2
    assert (score, start) == (pytest.approx(1.0), 600)


def test_alert_needs_three_consistent_matches():
    assert alerts(TAPE, cut(TAPE, 0, 80)) == []
    (notice,) = alerts(TAPE, cut(TAPE, 0, 120))
    assert (notice.kind, notice.at_s) == ("repeat", pytest.approx(3.2))
    assert notice.message == (
        "the tape has come round to where recording started; "
        "let the side now playing finish before stopping"
    )


def test_a_miss_resets_the_streak():
    other = noise(40, seed=5)
    matches = (cut(TAPE, 0, 80), other, cut(TAPE, 120, 200))
    assert alerts(TAPE, *matches) == []


def test_offset_jump_resets_streak():
    first = cut(TAPE, 0, 80)  # two matches, 200 steps behind
    later = cut(TAPE, 0, 120)  # three more, 280 steps behind
    assert alerts(TAPE, first, cut(later, 0, 80)) == []
    (notice,) = alerts(TAPE, first, later)
    assert notice.at_s == pytest.approx(4.0)


def test_offsets_within_the_tolerance_count_together():
    pieces = (cut(TAPE, 0, 40), cut(TAPE, 41, 81), cut(TAPE, 80, 120))
    assert [n.at_s for n in alerts(TAPE, *pieces)] == [pytest.approx(3.2)]


def test_the_tolerance_is_measured_from_the_first_match():
    # Each offset is 2 steps from the one before, the third 4 from the first.
    pieces = (cut(TAPE, 0, 40), cut(TAPE, 42, 82), cut(TAPE, 84, 124))
    assert alerts(TAPE, *pieces) == []


def test_alerts_once():
    notices = alerts(TAPE, TAPE, TAPE)
    assert [n.at_s for n in notices] == [pytest.approx(3.2)]


@pytest.mark.parametrize("size", [1_007, STEP, 10_000_000])
def test_any_number_of_frames_can_be_fed(size):
    notices = alerts(TAPE, TAPE, size=size)
    assert [n.at_s for n in notices] == [pytest.approx(3.2)]


def test_the_callers_buffer_may_be_reused():
    detector, buffer = RepeatDetector(LIVE), np.empty((700, CHANNELS), dtype=np.int16)
    audio = np.concatenate((TAPE, TAPE))
    found = []
    for at in range(0, len(audio), len(buffer)):
        piece = audio[at : at + len(buffer)]
        buffer[: len(piece)] = piece
        found.append(detector.feed(buffer[: len(piece)]))
        buffer[:] = 0
    assert [n.at_s for n in found if n] == [pytest.approx(3.2)]


def test_silent_audio_never_alerts():
    hush = noise(200, low=-90.0 + 5.0)
    assert alerts(hush, hush) == []


def test_rumble_below_the_high_pass_is_not_programme():
    t = np.arange(200 * STEP) / RATE
    # The loudness glides between random levels: a jump would not be rumble.
    levels = np.interp(t, np.arange(11) * 0.2, envelope(11))
    swell = 10 ** (levels / 20) * 32767
    mono = (swell * np.sin(2 * np.pi * 8.0 * t)).astype(np.int16)
    rumble = np.column_stack((mono, mono))
    assert alerts(rumble, rumble) == []


@pytest.mark.parametrize(
    "frames",
    [np.zeros((10, CHANNELS)), np.zeros(10, dtype=np.int16)],
    ids=["float", "mono"],
)
def test_other_kinds_of_frames_are_refused(frames):
    with pytest.raises(ValueError, match="int16"):
        RepeatDetector(LIVE).feed(frames)
