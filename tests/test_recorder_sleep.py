"""Sleep during a take: seen only on the boot clock, flagged, and part of the gap."""

import io
import os
import time

import pytest
from fakes import Absent, Audio, FakeClock, FakePlayer, Lost, Stall, harness, tone
from recording import Rig

from spool import record_cmd
from spool.limits import Limits
from spool.take import save_take

SLEPT_S = 600.0
FIRST = tone(-12, 1.0)
SECOND = tone(-20, 4.0, hz=300)
LONG = tone(-12, 4.0)
SHORT = Limits(reconnect_s=5.0, stall_s=2.0)


def kinds(notices):
    return [notice.kind for notice in notices]


def sleeping(clock, *at):
    """A boot clock that gains ``SLEPT_S`` as the clock reaches each time in ``at``."""
    return lambda: clock() + SLEPT_S * sum(clock() >= when for when in at)


def asleep_once(clock, woken):
    """A boot clock that has gained ``SLEPT_S`` from when ``woken()`` first holds."""
    return lambda: clock() + (SLEPT_S if woken() else 0.0)


def take(tmp_path, script, *at, **options):
    """A take during which the computer sleeps at each of the times ``at``."""
    clock = FakeClock()
    player = FakePlayer(script, clock)
    options.setdefault("boot", sleeping(clock, *at))
    record, notices, _ = harness(
        tmp_path, [], clock=clock, player=player, **options
    )
    return record, notices, clock


def test_a_sleep_the_stream_survives_is_noted_once_and_flagged(tmp_path):
    record, notices, _ = take(tmp_path, [Audio(LONG)], 1.0)
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["dropout"] and record.notices == tuple(notices)
    assert "the computer slept for about 600 s" in notices[0].message
    assert notices[0].at_s == 1.0
    assert record.flags == ("possible_dropout",)
    assert [segment.gap_before_s for segment in record.segments] == [0.0]


def test_a_sleep_during_the_wait_is_noted_then_and_joins_the_gap(tmp_path):
    clock, at = FakeClock(), []
    script = [Audio(FIRST), Absent(3.0), Audio(SECOND)]
    record, _, _ = harness(
        tmp_path,
        script,
        clock=clock,
        boot=sleeping(clock, 1.5),
        notify=lambda notice: at.append((notice.kind, clock())),
    )
    assert at == [("disconnected", 1.0), ("dropout", 2.0), ("resumed", 4.25)]
    assert record.segments[1].gap_before_s == pytest.approx(3.0 + SLEPT_S)
    assert record.flags == ("possible_dropout", "gap")


def test_each_sleep_is_noted_by_itself(tmp_path):
    script = [Audio(FIRST), Absent(5.0), Audio(SECOND)]
    record, notices, _ = take(tmp_path, script, 2.0, 4.0)
    assert kinds(notices) == ["disconnected", "dropout", "dropout", "resumed"]
    assert all("about 600 s" in notice.message for notice in notices[1:3])
    assert record.segments[1].gap_before_s == pytest.approx(5.0 + 2 * SLEPT_S)


def test_a_sleep_that_loses_the_stream_is_noted_before_the_loss(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), Absent(1.0), Audio(SECOND)], clock)
    record, notices, _ = harness(
        tmp_path,
        [],
        clock=clock,
        player=player,
        boot=asleep_once(clock, lambda: player.absent_until),
    )
    assert kinds(notices) == ["dropout", "disconnected", "resumed"]
    assert record.segments[1].gap_before_s == pytest.approx(1.0 + SLEPT_S)


def test_audio_read_after_waking_does_not_take_the_sleep_from_the_gap(tmp_path):
    # Audio already captured may still be read before the stream is found lost.
    record, notices, _ = take(
        tmp_path, [Audio(FIRST), Lost(), Audio(SECOND)], 0.5
    )
    assert kinds(notices) == ["dropout", "disconnected", "resumed"]
    assert record.segments[1].gap_before_s == pytest.approx(SLEPT_S)


def test_a_sleep_while_the_player_is_reopened_joins_the_gap(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), Lost(), Audio(SECOND)], clock)
    record, notices, _ = harness(
        tmp_path,
        [],
        clock=clock,
        player=player,
        boot=asleep_once(clock, lambda: len(player.streams) > 1),
    )
    assert kinds(notices) == ["disconnected", "dropout", "resumed"]
    assert record.segments[1].gap_before_s == pytest.approx(SLEPT_S)


def test_a_sleep_is_noted_when_the_player_never_comes_back(tmp_path):
    record, notices, clock = take(
        tmp_path,
        [Audio(FIRST), Absent(1000.0)],
        3.0,
        limits=SHORT,
        stop_requested=lambda: None,
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert kinds(notices) == ["disconnected", "dropout", "interrupted"]
    assert "possible_dropout" in record.flags
    assert clock() == pytest.approx(1.0 + 5.0)  # the wait is no shorter


def test_a_sleep_just_before_the_end_is_noted(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(LONG)], clock)
    stops = []

    def stop_requested():
        stops.append(player.stop_requested())
        return stops[-1]

    record, notices, _ = harness(
        tmp_path,
        [],
        clock=clock,
        player=player,
        stop_requested=stop_requested,
        boot=asleep_once(clock, lambda: any(stops)),
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["dropout"] and record.notices == tuple(notices)
    assert record.flags == ("possible_dropout",)


def test_a_failed_save_of_a_sleep_at_resume_leaves_no_stream_open(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), Lost(), Audio(SECOND)], clock)
    failed = []

    def save(take_dir, record):
        if not failed and "dropout" in kinds(record.notices):
            failed.append(True)
            raise RuntimeError("no save")
        save_take(take_dir, record)

    harness(
        tmp_path,
        [],
        clock=clock,
        player=player,
        boot=asleep_once(clock, lambda: len(player.streams) > 1),
        save=save,
    )
    assert failed and len(player.streams) == 2
    assert all(stream.closed for stream in player.streams)


def test_a_boot_clock_that_fails_at_the_end_still_lets_the_take_end(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(LONG)], clock)
    stops = []

    def stop_requested():
        stops.append(player.stop_requested())
        return stops[-1]

    def boot():
        if any(stops):
            raise OSError("no clock")
        return clock()

    record, _, _ = harness(
        tmp_path,
        [],
        clock=clock,
        player=player,
        stop_requested=stop_requested,
        boot=boot,
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")


def test_a_sleep_before_the_first_audio_is_in_no_gap(tmp_path):
    script = [Stall(2.0), Audio(FIRST), Absent(1.0), Audio(SECOND)]
    record, notices, _ = take(tmp_path, script, 1.0)
    assert kinds(notices) == ["dropout", "disconnected", "resumed"]
    gaps = [segment.gap_before_s for segment in record.segments]
    assert gaps == [0.0, pytest.approx(1.0)]


def test_a_sleep_does_not_move_the_cap(tmp_path):
    record, notices, clock = take(
        tmp_path,
        [Audio(tone(-12, 8.0))],
        1.0,
        cap_s=4.0,
        limits=Limits(first_audio_s=0.5),
    )
    assert record.stop_reason == "cap" and clock() == pytest.approx(4.5)
    assert kinds(notices) == ["dropout", "cap_reached"]


def test_a_small_difference_between_the_clocks_is_not_a_sleep(tmp_path):
    clock = FakeClock()
    record, notices, _ = harness(
        tmp_path,
        [Audio(LONG)],
        clock=clock,
        boot=lambda: clock() + (1.5 if clock() >= 1.0 else 0.0),
    )
    assert notices == [] and record.flags == ()


def test_record_measures_sleep_on_the_boot_clock_it_is_given(tmp_path):
    rig = Rig(tmp_path)
    boot = asleep_once(rig.clock, lambda: rig.take_reads >= 8)
    assert rig.record(boot_clock=boot) == 0
    record = rig.take()
    assert "possible_dropout" in record.flags
    assert "about 600 s" in record.notices[0].message
    assert "possible dropout" in rig.said()


def test_the_real_boot_clock_is_the_one_that_runs_during_sleep():
    read_end, write_end = os.pipe()
    try:
        surroundings = record_cmd.terminal_io(read_end, io.StringIO(), False)
    finally:
        os.close(read_end)
        os.close(write_end)
    assert surroundings.boot_clock.func is time.clock_gettime
    assert surroundings.boot_clock.args == (time.CLOCK_BOOTTIME,)
    assert surroundings.clock is time.monotonic
