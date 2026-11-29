"""Side timing judged by spacing between switches, wherever the capture starts."""

import pytest
from synth import blocks, programme, quiet, write_wav

from spool.scoring import timing_evidence
from spool.sides import main, propose

TAPE_MINUTES = 4  # 120 s sides: a distance fits fully from 117.6 to 130.8 s
LONE = "no other switch to compare with"


def capture(*lengths: float) -> tuple:
    """Programme stretches of the given lengths separated by 8 s quiet gaps."""
    segments = [programme(lengths[0])]
    for length in lengths[1:]:
        segments += [quiet(8), programme(length)]
    return blocks(*segments)


def by_start(*lengths: float) -> dict:
    result = propose(capture(*lengths), tape_minutes=TAPE_MINUTES)
    return {candidate.gap_start: candidate for candidate in result}


def timing_reason(candidate) -> str:
    return candidate.reasons[-1]


def test_a_capture_starting_mid_side_gives_both_switches_full_timing():
    found = by_start(50, 116, 40)

    assert {start: c.timing_fit for start, c in found.items()} == {50: 1.0, 174: 1.0}
    assert timing_reason(found[50]) == (
        "+0.20 0:02:04.00 before the gap at 0:02:54.00 fits the expected side "
        "spacing 1 x 0:02:00.00 (+3.3%)"
    )
    assert timing_reason(found[174]) == (
        "+0.20 0:02:04.00 after the gap at 0:00:50.00 fits the expected side "
        "spacing 1 x 0:02:00.00 (+3.3%)"
    )


def test_switches_two_sides_apart_fit_when_one_left_no_gap():
    found = by_start(50, 240, 40)

    assert {start: c.timing_fit for start, c in found.items()} == {50: 1.0, 298: 1.0}
    assert all("spacing 2 x 0:02:00.00" in timing_reason(c) for c in found.values())


def test_a_false_candidate_that_fits_nothing_is_penalised_and_ranks_last():
    # 98 s is 98, 48 and 76 s from the three references: none is near a side.
    result = propose(capture(50, 40, 68, 40), tape_minutes=TAPE_MINUTES)

    assert [c.gap_start for c in result] == [50, 174, 98]
    assert [c.timing_fit for c in result] == [1.0, 1.0, 0.0]
    assert timing_reason(result[-1]).startswith("-0.15 ")


def test_a_capture_from_a_side_start_keeps_full_timing_for_its_first_switch():
    found = by_start(122, 53, 40)

    assert found[122].timing_fit == 1.0
    assert timing_reason(found[122]) == (
        "+0.20 0:02:02.00 after programme start fits the expected side end "
        "1 x 0:02:00.00 (+1.7%)"
    )
    assert found[183].timing_fit == 0.0
    assert timing_reason(found[183]).startswith("-0.15 ")


def test_on_equal_fit_the_programme_start_is_preferred():
    # The second gap also fits 1 x a side after the first.
    found = by_start(122, 116, 40)

    assert "after programme start" in timing_reason(found[246])
    assert "spacing" not in timing_reason(found[246])


def test_on_equal_fit_the_earliest_other_gap_is_preferred():
    found = by_start(50, 116, 116, 40)

    assert "after the gap at 0:00:50.00" in timing_reason(found[174])
    assert "after the gap at 0:00:50.00" in timing_reason(found[298])


def test_the_order_of_the_other_gaps_does_not_matter():
    timing = timing_evidence(174, 0, (298, 50), TAPE_MINUTES)

    assert "after the gap at 0:00:50.00" in timing.reason


def test_a_better_fit_beats_the_programme_start():
    timing = timing_evidence(133, 0, (9,), TAPE_MINUTES)

    assert timing.fit == 1.0
    assert "after the gap at 0:00:09.00" in timing.reason


def test_on_an_equal_partial_fit_the_programme_start_is_preferred():
    # 30 minute sides: 1719 and 2007 s are both 45 s outside the window.
    timing = timing_evidence(1719.0, 0.0, (3726.0,), 60)

    assert timing.fit == pytest.approx(0.5)
    assert "after programme start" in timing.reason


def test_on_an_equal_partial_fit_the_earliest_other_gap_is_preferred():
    # The same two distances, this time to the gaps before and after.
    timing = timing_evidence(3719.0, None, (5726.0, 2000.0), 60)

    assert timing.fit == pytest.approx(0.5)
    assert "after the gap at 0:33:20.00" in timing.reason


@pytest.mark.parametrize("programme_start", [None, 100, 200])
def test_a_programme_start_not_before_the_gap_is_not_a_reference(programme_start):
    timing = timing_evidence(100, programme_start, (224,), TAPE_MINUTES)

    assert timing.fit == 1.0
    assert "before the gap at 0:03:44.00" in timing.reason


@pytest.mark.parametrize(
    ("start", "fit", "points"),
    [(50, 0.0, 0.0), (113, 0.233, 0.0), (116, 0.733, 0.107), (124, 1.0, 0.2)],
    ids=["far", "weak", "near", "fits"],
)
def test_a_lone_candidate_is_never_penalised(start, fit, points):
    envelope = capture(start, 40)

    (timed,) = propose(envelope, tape_minutes=TAPE_MINUTES)
    (plain,) = propose(envelope)

    assert timed.timing_fit == pytest.approx(fit, abs=0.001)
    assert timed.score == pytest.approx(plain.score + points, abs=0.001)
    assert timing_reason(timed).startswith(f"{points:+.2f} ")
    assert (LONE in timing_reason(timed)) is (points == 0)
    assert "after programme start" in timing_reason(timed)


@pytest.mark.parametrize("programme_start", [None, 100, 200])
def test_a_lone_candidate_with_nothing_to_measure_from_has_no_fit(programme_start):
    timing = timing_evidence(100, programme_start, (), TAPE_MINUTES)

    assert timing.fit is None
    assert timing.points == 0
    assert LONE in timing.reason


def test_a_proposal_with_nothing_to_measure_from_is_still_made():
    # Short runs, each followed by quiet, never become the programme start. The
    # blip just before each stops it counting as a thump.
    runs = (programme(0.5), quiet(0.5), programme(2.5), quiet(2)) * 4

    (candidate,) = propose(
        blocks(*runs, quiet(8), programme(40)), tape_minutes=TAPE_MINUTES
    )

    assert candidate.gap_start == 20
    assert candidate.timing_fit is None
    assert timing_reason(candidate) == (
        f"+0.00 {LONE}: no programme start before this gap"
    )


def test_without_tape_minutes_several_switches_get_no_timing():
    result = propose(capture(50, 116, 116, 40))

    assert [c.timing_fit for c in result] == [None, None, None]
    assert not any(
        "expected side" in reason or LONE in reason
        for candidate in result
        for reason in candidate.reasons
    )


def test_the_report_says_timing_uses_the_spacing_between_switches(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [quiet(12), programme(40)])

    assert main([str(path), "--tape-minutes", "4"]) == 0
    assert (
        "Timing uses the spacing between switches and the time since "
        "the first sustained programme: 0:00:12.00"
    ) in capsys.readouterr().out
