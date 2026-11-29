"""End to end: synthetic WAV file through ffmpeg to proposals."""

import pytest
from synth import SILENT_DB, Seg, programme, quiet, write_wav

from spool.sides import detect_sides


def detect(tmp_path, *segments, **options):
    return detect_sides(write_wav(tmp_path / "capture.wav", list(segments)), **options)


def test_clear_flip_is_proposed_with_generous_cuts(tmp_path):
    result = detect(tmp_path, programme(40), quiet(8), programme(40))

    assert len(result) == 1
    flip = result[0]
    assert flip.gap_start == pytest.approx(40, abs=0.5)
    assert flip.gap_end == pytest.approx(48, abs=0.5)
    assert flip.duration == pytest.approx(8, abs=0.5)
    # Both sides keep the whole quiet gap.
    assert flip.previous_side_end == flip.gap_end
    assert flip.next_side_start == flip.gap_start
    assert 0 < flip.score <= 1
    assert flip.reasons


def test_flip_broken_by_short_blips_is_one_candidate(tmp_path):
    blip = Seg(0.25, -28)
    result = detect(
        tmp_path,
        programme(40),
        quiet(2.5), blip, quiet(3), blip, quiet(2.5), blip, quiet(3),
        programme(40),
    )

    assert len(result) == 1
    assert result[0].duration == pytest.approx(11.75, abs=0.5)
    assert result[0].transient_count == 3


def test_transients_that_stay_below_the_quiet_level_are_counted(tmp_path):
    clunk = Seg(0.25, -60, spike=-20)
    result = detect(
        tmp_path, programme(40), quiet(4), clunk, quiet(3), clunk, quiet(4.5), programme(40)
    )

    assert len(result) == 1
    assert result[0].transient_count == 2


def test_change_in_channel_balance_is_measured_and_raises_the_score(tmp_path):
    same = detect(tmp_path, programme(40, -25, -27), quiet(10), programme(40, -25, -27))
    changed = detect(tmp_path, programme(40, -25, -27), quiet(10), programme(40, -25, -37))

    assert same[0].balance_change_db == pytest.approx(0, abs=1)
    assert changed[0].balance_change_db == pytest.approx(10, abs=1.5)
    assert changed[0].score > same[0].score


def test_speech_like_pauses_are_not_flips(tmp_path):
    sentences = []
    for pause in (0.5, 1.0, 2.5, 0.25, 3.5, 1.5, 2.0):
        sentences += [programme(3), quiet(pause, -55)]
    short_words = [quiet(1.0, -55), programme(0.5)] * 8

    result = detect(tmp_path, *sentences, programme(15), *short_words, programme(20))

    assert result == ()


def test_long_blank_with_periodic_clicks_yields_nothing(tmp_path):
    click = Seg(0.25, -35)
    blank = [quiet(5.75, -64), click] * 30

    assert detect(tmp_path, *blank) == ()
    assert detect(tmp_path, programme(40), *blank) == ()


def test_blank_with_occasional_long_clicks_yields_nothing(tmp_path):
    long_click = Seg(1.5, -35)
    blank = [quiet(6, -64), long_click] * 20

    result = detect(tmp_path, programme(40), quiet(45, -64), long_click, *blank, quiet(60, -64))

    assert result == ()


def test_file_with_only_digital_silence_yields_nothing(tmp_path):
    assert detect(tmp_path, Seg(60, SILENT_DB)) == ()


def test_lead_silence_is_not_a_flip(tmp_path):
    assert detect(tmp_path, quiet(10), programme(40)) == ()


@pytest.mark.parametrize(("burst", "expected"), [(8, 0), (12, 1)])
def test_audio_before_a_gap_must_be_long_enough_to_be_programme(tmp_path, burst, expected):
    result = detect(tmp_path, programme(burst), quiet(10), programme(40))

    assert len(result) == expected


def test_end_of_file_silence_is_not_a_flip(tmp_path):
    assert detect(tmp_path, programme(40), quiet(10)) == ()


def test_blank_tail_that_hides_a_flip_yields_nothing(tmp_path):
    result = detect(tmp_path, programme(40), quiet(35), Seg(0.25, -28), quiet(8), programme(40))

    assert result == ()


def test_tape_minutes_adds_timing_evidence(tmp_path):
    result = detect(tmp_path, programme(62), quiet(8), programme(30), tape_minutes=2.0)

    assert result[0].timing_fit == pytest.approx(1.0)
