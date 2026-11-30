"""Warnings, input bounds and how the score is explained."""

import dataclasses
import json
import re
import warnings

import pytest
from synth import blocks, programme, quiet, write_wav
from test_wav_header import claim_data_size

from spool.sides import analyse, detect_sides, main, propose

POINTS = re.compile(r"^([+-]\d\.\d\d) \S")
ADDRESS = re.compile(r"0x[0-9a-f]+")  # ffmpeg's log prefixes differ on every run


@pytest.fixture
def switch():
    return blocks(programme(60), quiet(8), programme(60))


@pytest.fixture
def damaged(tmp_path):
    """A capture cut off in the middle of a sample frame, with a stale header."""
    path = write_wav(tmp_path / "a.wav", [programme(40)])
    claim_data_size(path, 32_000)
    path.write_bytes(path.read_bytes() + b"\x01\x02\x03")
    return path


def test_decode_errors_on_success_are_warned_about(damaged, capsys):
    assert main([str(damaged), "--json"]) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert any("ffmpeg reported errors" in text for text in payload["warnings"])
    assert "warning:" in captured.err


def test_clean_file_has_no_warnings(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [programme(5)])

    assert main([str(path)]) == 0
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("value", ["1e308", "1e-308", "5e-324", "601", "0.5"])
def test_tape_minutes_out_of_range_is_refused(tmp_path, capsys, value):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(40)])

    with pytest.raises(SystemExit) as exit_info:
        main([str(path), "--tape-minutes", value])

    assert exit_info.value.code == 2
    assert "between 1 and 600" in capsys.readouterr().err


@pytest.mark.parametrize("minutes", [1, 600])
def test_tape_minutes_limits_are_allowed(switch, minutes):
    assert len(propose(switch, tape_minutes=minutes)) == 1


@pytest.mark.parametrize("minutes", [None, 2, 60])
def test_each_reason_shows_its_signed_points(switch, minutes):
    candidate = propose(switch, tape_minutes=minutes)[0]

    matches = [POINTS.match(reason) for reason in candidate.reasons]

    assert all(matches), candidate.reasons
    total = sum(float(match.group(1)) for match in matches)
    assert total == pytest.approx(candidate.score, abs=0.011)
    assert candidate.reasons[0].startswith("+0.30 ")


def test_a_penalty_shows_a_minus_sign():
    # Two switches 68 s apart: neither fits a 30 minute side.
    envelope = blocks(programme(60), quiet(8), programme(60), quiet(8), programme(60))

    candidate = propose(envelope, tape_minutes=60)[0]

    assert any(reason.startswith("-0.15 ") for reason in candidate.reasons)


def test_analysis_result_is_immutable(tmp_path):
    result = analyse(write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(40)]))

    hash(result)  # fails if any collection inside is mutable
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.analysed_seconds = 0.0


def without_addresses(messages):
    return [ADDRESS.sub("", message) for message in messages]


def test_detect_sides_passes_every_warning_on_to_its_caller(damaged):
    expected = analyse(damaged).warnings

    with pytest.warns(UserWarning) as caught:
        detect_sides(damaged)

    assert len(expected) == 2
    issued = [str(warning.message) for warning in caught]
    assert without_addresses(issued) == without_addresses(expected)
    assert {warning.filename for warning in caught} == {__file__}


def test_detect_sides_is_silent_about_a_sound_file(tmp_path):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(40)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(detect_sides(path)) == 1
