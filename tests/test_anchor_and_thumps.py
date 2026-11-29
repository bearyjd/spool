"""Where side timing starts, and short loud noises inside a switch."""

import json

import pytest
from synth import blocks, programme, quiet, write_wav

from spool.sides import main, propose


def noise(seconds):
    return programme(seconds)


def between_programme(*middle):
    return blocks(programme(60), *middle, programme(60))


def spans(candidates):
    return sorted((c.gap_start, c.gap_end) for c in candidates)


def report(capsys, tmp_path, *segments, arguments=()):
    path = write_wav(tmp_path / "a.wav", list(segments))
    assert main([str(path), "--json", *arguments]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    "lead",
    [
        (noise(1.5), quiet(40)),
        (noise(1.5), quiet(15)),  # programme starts inside the noise's window
        (noise(4), quiet(60)),
        (quiet(10), noise(2.75), quiet(5)),
    ],
    ids=["click", "click-near", "long-noise", "thump"],
)
def test_timing_starts_at_the_first_sustained_programme(tmp_path, capsys, lead):
    start = sum(segment.seconds for segment in lead)

    payload = report(
        capsys, tmp_path, *lead, programme(62), quiet(8), programme(30),
        arguments=("--tape-minutes", "2"),
    )

    assert payload["programme_start"] == start
    assert payload["candidates"][0]["timing_fit"] == 1.0


def test_early_click_does_not_shift_an_hour_long_timeline():
    envelope = blocks(
        quiet(120), noise(1.5), quiet(478.5), programme(31 * 60), quiet(8), programme(60)
    )

    assert propose(envelope, tape_minutes=60)[0].timing_fit == 1.0


def test_programme_start_is_printed(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [quiet(12), programme(40)])

    assert main([str(path)]) == 0
    assert "first sustained programme: 0:00:12.00" in capsys.readouterr().out


def test_missing_programme_start_is_stated(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [quiet(40)])

    assert main([str(path)]) == 0
    assert "first sustained programme: none found" in capsys.readouterr().out


@pytest.mark.parametrize(
    "middle",
    [
        (quiet(5), noise(1.25), quiet(5)),  # used to split into two
        (quiet(2.5), noise(1.25), quiet(2.5)),  # used to hide the switch
        (quiet(4), noise(2.75), quiet(4)),
        (quiet(4), noise(1.25), quiet(4), noise(2), quiet(4)),
    ],
    ids=["split", "hidden", "long-thump", "two-thumps"],
)
def test_short_thumps_stay_inside_one_gap(middle):
    length = sum(segment.seconds for segment in middle)

    result = propose(between_programme(*middle))

    assert spans(result) == [(60, 60 + length)]


def test_three_seconds_of_audio_is_not_a_thump():
    result = propose(between_programme(quiet(5), noise(3), quiet(5)))

    assert spans(result) == [(60, 65), (68, 73)]


def test_noise_close_to_programme_is_not_bridged():
    result = propose(between_programme(quiet(1.75), noise(1.5), quiet(8)))

    assert spans(result) == [(63.25, 71.25)]


@pytest.mark.parametrize(
    "middle",
    [
        (quiet(1.75), noise(2), quiet(1.75)),
        (quiet(3), noise(1.25)) * 4 + (quiet(3),),
        (noise(2), quiet(1.25)) * 10,
        (quiet(4), noise(1.25), quiet(4), noise(1.25), quiet(4), noise(1.25), quiet(4)),
    ],
    ids=["phrase-between-pauses", "slow-speech", "quick-speech", "three-thumps"],
)
def test_bridging_does_not_turn_speech_into_a_switch(middle):
    assert propose(between_programme(*middle)) == ()


def test_noisy_blank_tape_after_programme_yields_nothing():
    blank = (quiet(4), noise(2)) * 30

    assert propose(blocks(programme(60), *blank, quiet(60))) == ()


def test_quiet_gap_then_one_noise_then_blank_yields_nothing():
    assert propose(blocks(programme(60), quiet(8), noise(2), quiet(60))) == ()


def test_short_phrases_still_count_as_preceding_programme():
    speech = (noise(1.25), quiet(0.5)) * 20

    assert len(propose(blocks(*speech, quiet(8), programme(60)))) == 1
