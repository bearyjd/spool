"""A take in which no programme was heard is flagged, however it ended."""

import pytest
from fakes import (
    Absent,
    Audio,
    FakeClock,
    FakePlayer,
    Stall,
    harness,
    tone,
    zeros,
)
from recording import TAKE, Rig

from spool.levels import to_frames
from spool.limits import Limits
from spool.monitor import Monitor
from spool.status import render_status
from spool.take import load_take

HISS = tone(-70, 4.0)
MUSIC = tone(-12, 4.0)


@pytest.mark.parametrize(
    "audio",
    [HISS, zeros(4.0), tone(-12, 2.5) + HISS],
    ids=["hiss", "zeros", "too-short-a-sound"],
)
def test_a_take_without_programme_is_flagged_and_still_complete(tmp_path, audio):
    record, notices, take_dir = harness(tmp_path, [Audio(audio)])
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert record.flags == ("no_programme",)
    assert {notice.kind for notice in notices} <= {"zeros"}  # no new notice
    assert load_take(take_dir) == record


@pytest.mark.parametrize(
    "audio",
    [MUSIC, HISS + tone(-12, 3.0), MUSIC + HISS],
    ids=["music", "music-after-hiss", "hiss-after-music"],
)
def test_a_take_with_programme_is_not_flagged(tmp_path, audio):
    record, _, _ = harness(tmp_path, [Audio(audio)])
    assert record.flags == ()


@pytest.mark.parametrize(
    "first, second, flagged",
    [(HISS, HISS, True), (HISS, MUSIC, False), (MUSIC, HISS, False)],
    ids=["hiss", "later-music", "earlier-music"],
)
def test_segments_are_judged_as_one_take(tmp_path, first, second, flagged):
    script = [Audio(first), Absent(1.0), Audio(second)]
    record, _, _ = harness(tmp_path, script)
    assert len(record.segments) == 2
    assert ("no_programme" in record.flags) is flagged


@pytest.mark.parametrize(
    "script, limits, stop, reason",
    [
        ([Audio(tone(-70, 1.0))], Limits(), "owner", "owner"),
        ([Audio(tone(-12, 1.0))], Limits(), "terminated", "terminated"),
        ([Audio(HISS), Stall(9.0)], Limits(startup_s=6.0), None, "startup_timeout"),
        ([Audio(HISS), Absent(1000.0)], Limits(reconnect_s=5.0), None, "disconnect"),
    ],
    ids=["short", "terminated", "startup", "lost"],
)
def test_however_it_ended(tmp_path, script, limits, stop, reason):
    clock = FakeClock()
    player = FakePlayer(script, clock, stop=stop)
    record, _, _ = harness(tmp_path, [], clock=clock, player=player, limits=limits)
    assert record.stop_reason == reason
    assert "no_programme" in record.flags


@pytest.mark.parametrize(
    "script",
    [[], [Stall(9.0)]],
    ids=["stopped-at-once", "startup-timeout"],
)
def test_a_take_without_any_audio_gets_no_verdict(tmp_path, script):
    record, _, _ = harness(tmp_path, script, limits=Limits(startup_s=3.0))
    assert record.segments == () and "no_programme" not in record.flags


def test_confirming_play_is_not_hearing_programme():
    monitor = Monitor(Limits())
    assert not monitor.heard_no_programme  # nothing has been measured
    monitor.confirm_play()
    monitor.feed(to_frames(HISS))
    assert monitor.heard_no_programme
    monitor.feed(to_frames(MUSIC))
    assert not monitor.heard_no_programme


def test_the_summary_and_status_show_it(tmp_path):
    rig = Rig(tmp_path)

    def hiss_in_the_take(number, reads):
        if number == TAKE:
            rig.player.level_db = -90.0
        rig.stop_in_take(number, reads)

    rig.player.on_read = hiss_in_the_take
    assert rig.record() == 0
    assert "flags: no programme" in rig.said()
    assert "flags: no programme" in render_status(rig.library)
