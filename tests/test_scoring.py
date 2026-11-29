"""Detection rules on hand-built envelopes, so hour-long timelines cost nothing."""

import dataclasses

import pytest
from synth import Seg, blocks, programme, quiet

from spool.sides import propose

MINUTE = 60.0


def flip_at(*lengths: float, gap: float = 8.0) -> tuple:
    """Programme stretches of the given lengths separated by quiet gaps."""
    segments = [programme(lengths[0])]
    for length in lengths[1:]:
        segments += [quiet(gap), programme(length)]
    return blocks(*segments)


@pytest.mark.parametrize(
    ("gap", "expected"), [(3.75, 0), (4.0, 1), (30.0, 1), (30.25, 0), (600.0, 0)]
)
def test_only_flip_like_lengths_are_proposed(gap, expected):
    assert len(propose(flip_at(60, 60, gap=gap))) == expected


def test_preceding_programme_is_required():
    envelope = blocks(quiet(60), programme(5), quiet(8), programme(60))

    assert propose(envelope) == ()


def test_following_programme_is_evidence_not_a_requirement():
    followed = propose(flip_at(60, 60))[0]
    trailing = propose(blocks(programme(60), quiet(8), programme(3.5), quiet(60)))[0]

    assert followed.score > trailing.score
    assert any("little programme" in reason for reason in trailing.reasons)


def test_gap_broken_too_heavily_is_rejected():
    burst = [quiet(1.5), programme(1.0)] * 5

    assert propose(blocks(programme(60), *burst, quiet(1.5), programme(60))) == ()


def test_gap_with_five_short_blips_is_still_proposed():
    blips = [quiet(1.5), programme(0.5)] * 5

    result = propose(blocks(programme(60), *blips, quiet(2), programme(60)))

    assert [candidate.transient_count for candidate in result] == [5]


def test_a_heavily_interrupted_gap_scores_lower():
    clean = propose(blocks(programme(60), quiet(7.5), programme(1), quiet(3.5), programme(60)))[0]
    broken = [quiet(2), programme(1)] * 3
    noisy = propose(blocks(programme(60), *broken, quiet(2.5), programme(60)))[0]

    assert noisy.score < clean.score
    assert any("not quiet" in reason for reason in noisy.reasons)


def test_balance_is_unknown_without_enough_programme_after():
    result = propose(blocks(programme(60), quiet(8), programme(3.5), quiet(60)))

    assert result[0].balance_change_db is None


def test_typical_length_scores_higher_than_an_unusual_one():
    typical = propose(flip_at(60, 60, gap=10))[0]
    unusual = propose(flip_at(60, 60, gap=25))[0]

    assert typical.score > unusual.score


def test_sides_of_a_c60_fit_the_expected_times():
    envelope = flip_at(31 * MINUTE, 31.5 * MINUTE, 5 * MINUTE)

    result = propose(envelope, tape_minutes=60)

    assert [candidate.timing_fit for candidate in result] == [1.0, 1.0]
    assert any("expected side" in reason for reason in result[0].reasons)


def test_timing_ranks_but_does_not_filter():
    envelope = flip_at(12 * MINUTE, 19.5 * MINUTE, 5 * MINUTE)

    result = propose(envelope, tape_minutes=60)

    assert len(result) == 2
    assert result[0].gap_start > result[1].gap_start
    assert result[0].score > result[1].score
    assert result[1].timing_fit == 0.0


def test_timing_fit_falls_off_gradually():
    near = propose(flip_at(33.5 * MINUTE, 5 * MINUTE), tape_minutes=60)[0]

    assert 0 < near.timing_fit < 1


def test_side_time_starts_at_the_first_programme_not_the_file_start():
    envelope = blocks(quiet(10 * MINUTE), programme(31 * MINUTE), quiet(8), programme(60))

    assert propose(envelope, tape_minutes=60)[0].timing_fit == 1.0


def test_without_tape_minutes_there_is_no_timing_evidence():
    result = propose(flip_at(60, 60))[0]

    assert result.timing_fit is None
    assert not any("expected side" in reason for reason in result.reasons)


@pytest.mark.parametrize("minutes", [0, -60, float("nan"), float("inf")])
def test_invalid_tape_minutes_is_rejected(minutes):
    with pytest.raises(ValueError, match="tape minutes"):
        propose(flip_at(60, 60), tape_minutes=minutes)


def test_an_hour_of_blank_with_clicks_yields_nothing():
    blank = [quiet(5.75, -64), Seg(0.25, -35)] * 600

    assert propose(blocks(*blank), tape_minutes=60) == ()


def test_candidates_are_immutable_all_the_way_down():
    candidate = propose(flip_at(60, 60))[0]

    hash(candidate)  # fails if any collection inside is mutable
    for field in dataclasses.fields(candidate):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(candidate, field.name, None)


def test_empty_envelope_yields_nothing():
    assert propose(()) == ()
