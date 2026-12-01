"""Faults during a take: waiting for the player, resuming, and the live checks."""

import errno
import os
import stat
from types import SimpleNamespace

import pytest
from fakes import (
    PLAYER,
    Absent,
    Audio,
    FakeClock,
    FakeMixer,
    FakePlayer,
    Late,
    Lost,
    Moved,
    Overrun,
    Stall,
    harness,
    tone,
    zeros,
)

from spool.audio.base import Identity, PlayerBusy, SourceError, StreamLost
from spool.faults import wait_for_player
from spool.limits import BYTES_PER_FRAME, RATE, Limits
from spool.take import load_take

OTHER = Identity(PLAYER.usb_id, "SN0002", "1/7")
REPLUGGED = Identity(PLAYER.usb_id, PLAYER.serial, "1/9")
HEADER_BYTES = 44
FIRST = tone(-12, 0.5)
SECOND = tone(-20, 0.5, hz=300)
FOREIGN = tone(-6, 0.25, hz=1000)
SHORT = Limits(reconnect_s=5.0, stall_s=2.0)
EVERY = Limits(disk_check_s=0.5)  # gain and overruns are checked this often
# Silent loss shows within a few seconds of synthetic audio.
TIGHT = Limits(dropout_jitter_s=0.5, dropout_tolerance_ppm=1000.0)


def segment_audio(take_dir, position):
    """The audio bytes of one of the take's segments."""
    return (take_dir / f"seg-{position:03d}.wav").read_bytes()[HEADER_BYTES:]


def kinds(notices):
    return [notice.kind for notice in notices]


def frames(pcm):
    return len(pcm) // BYTES_PER_FRAME


def run(tmp_path, script, *, player=None, clock=None, **options):
    """A take on a player that never asks for a stop unless told to."""
    clock = clock or FakeClock()
    player = player or FakePlayer(script, clock)
    options.setdefault("limits", SHORT)
    return harness(tmp_path, [], clock=clock, player=player, **options)


def test_player_returning_resumes_new_segment(tmp_path):
    clock = FakeClock()
    script = [Audio(FIRST), Absent(3.0, back=REPLUGGED), Audio(SECOND)]
    record, notices, take_dir = run(tmp_path, script, clock=clock)
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert [segment.file for segment in record.segments] == [
        "seg-001.wav",
        "seg-002.wav",
    ]
    assert segment_audio(take_dir, 1) == FIRST
    assert segment_audio(take_dir, 2) == SECOND
    assert [segment.frames for segment in record.segments] == [frames(FIRST)] * 2
    assert record.segments[1].gap_before_s == pytest.approx(3.0)  # the outage
    assert kinds(notices) == ["disconnected", "resumed"]
    assert [notice.at_s for notice in notices] == [0.5, 0.5]
    assert record.flags == ("gap", "no_programme") and load_take(take_dir) == record


def test_the_first_segment_is_closed_and_saved_before_the_wait(tmp_path):
    clock, seen = FakeClock(), []
    take_dir = tmp_path / "002" / "takes" / "01"

    def sleep(seconds):
        if not seen:
            seen.append((load_take(take_dir), segment_audio(take_dir, 1)))
        clock.advance(seconds)

    script = [Audio(FIRST), Absent(3.0), Audio(SECOND)]
    run(tmp_path, script, clock=clock, sleep=sleep)
    [(saved, audio)] = seen
    assert saved.status == "recording" and saved.segments[0].frames == frames(FIRST)
    assert kinds(saved.notices) == ["disconnected"] and audio == FIRST


def test_player_not_returning_ends_interrupted(tmp_path):
    clock = FakeClock()
    script = [Audio(FIRST), Absent(1000.0), Audio(SECOND)]
    record, notices, take_dir = run(tmp_path, script, clock=clock, limits=Limits())
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert clock() == pytest.approx(0.5 + 300.0)
    assert kinds(notices) == ["disconnected", "interrupted"]
    assert record.flags == ("possibly_truncated", "no_programme")
    assert len(record.segments) == 1 and segment_audio(take_dir, 1) == FIRST
    assert load_take(take_dir) == record


def test_the_player_is_polled_each_second(tmp_path):
    clock, slept = FakeClock(), []

    def sleep(seconds):
        slept.append(seconds)
        clock.advance(seconds)

    run(tmp_path, [Absent(1000.0), Audio(FIRST)], clock=clock, sleep=sleep)
    assert slept == [1.0] * 5


def test_other_player_is_never_accepted(tmp_path):
    clock, log = FakeClock(), []
    script = [Audio(FIRST), Absent(1.0, back=OTHER), Audio(FOREIGN)]
    player = FakePlayer(script, clock, log=log)
    mixer = FakeMixer(log=log)
    record, _, take_dir = run(tmp_path, [], clock=clock, player=player, mixer=mixer)
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert log.count(("open",)) == 1  # never opened again
    assert {call[1] for call in mixer.calls} == {PLAYER}
    assert segment_audio(take_dir, 1) == FIRST and len(record.segments) == 1


def test_stall_alerts_after_deadline_and_recovers(tmp_path):
    clock, at = FakeClock(), []
    script = [Audio(FIRST), Stall(2.5), Audio(SECOND)]
    record, _, take_dir = run(
        tmp_path, script, clock=clock, notify=lambda n: at.append((n.kind, clock()))
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert [kind for kind, _ in at] == ["no_frames", "resumed"]
    assert at[0][1] == pytest.approx(0.5 + 2.0)  # the stall deadline
    assert segment_audio(take_dir, 1) == FIRST
    assert segment_audio(take_dir, 2) == SECOND
    assert record.segments[1].gap_before_s == pytest.approx(2.5)  # the stall
    assert record.flags == ("gap", "no_programme")


def test_a_pause_shorter_than_the_deadline_is_no_stall(tmp_path):
    script = [Audio(FIRST), Stall(1.5), Audio(SECOND)]
    _, notices, take_dir = run(tmp_path, script)
    assert notices == [] and segment_audio(take_dir, 1) == FIRST + SECOND


def test_a_stream_that_never_delivers_is_a_stall(tmp_path):
    clock = FakeClock()
    record, notices, _ = run(
        tmp_path, [Stall(100.0)], clock=clock, stop_requested=lambda: None
    )
    assert (record.status, record.stop_reason) == ("interrupted", "stall")
    assert kinds(notices) == ["no_frames", "interrupted"] and record.segments == ()
    assert clock() == pytest.approx(2.0 + 5.0)


def test_stall_without_recovery_is_interrupted(tmp_path):
    record, notices, take_dir = run(
        tmp_path, [Audio(FIRST), Stall(100.0)], stop_requested=lambda: None
    )
    assert (record.status, record.stop_reason) == ("interrupted", "stall")
    assert kinds(notices) == ["no_frames", "interrupted"]
    assert record.flags == ("possibly_truncated", "no_programme")
    assert segment_audio(take_dir, 1) == FIRST


@pytest.mark.parametrize(
    "kind,reason,notice,named",
    [
        ("stall", "stall", "no_frames", "frames stopped"),
        ("disconnect", "disconnect", "disconnected", "was lost"),
        ("restart", "disconnect", "disconnected", "restarted"),
        ("error", "disconnect", "disconnected", "error"),
    ],
)
def test_stream_loss_kinds(tmp_path, kind, reason, notice, named):
    script = [Audio(FIRST), Lost(kind), Stall(100.0)]
    record, notices, _ = run(tmp_path, script, stop_requested=lambda: None)
    assert record.stop_reason == reason
    assert kinds(notices) == [notice, "interrupted"] and named in notices[0].message


@pytest.mark.parametrize("returns", [True, False])
@pytest.mark.parametrize("target", [OTHER, REPLUGGED, None])
def test_moved_stream_never_reaches_master(tmp_path, returns, target):
    after = [Audio(SECOND)] if returns else [Stall(100.0)]
    script = [Audio(FIRST), Moved(target, FOREIGN), *after]
    options = {} if returns else {"stop_requested": lambda: None}
    record, notices, take_dir = run(tmp_path, script, **options)
    assert segment_audio(take_dir, 1) == FIRST
    if returns:
        assert (record.status, record.stop_reason) == ("complete", "owner")
        assert kinds(notices) == ["moved", "resumed"]
        assert segment_audio(take_dir, 2) == SECOND and len(record.segments) == 2
    else:
        assert (record.status, record.stop_reason) == ("interrupted", "moved")
        assert kinds(notices) == ["moved", "interrupted"]
        assert len(record.segments) == 1


def test_foreign_audio_during_the_wait_is_not_accepted(tmp_path):
    script = [Audio(FIRST), Lost(), Moved(OTHER, FOREIGN), Audio(SECOND)]
    record, notices, take_dir = run(tmp_path, script)
    assert segment_audio(take_dir, 2) == SECOND and len(record.segments) == 2
    assert kinds(notices) == ["disconnected", "resumed"]


def test_a_reopened_stream_without_frames_is_tried_again(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), Lost(), Stall(3.0), Audio(SECOND)], clock)
    record, _, take_dir = run(tmp_path, [], clock=clock, player=player)
    assert record.status == "complete" and segment_audio(take_dir, 2) == SECOND
    assert len(player.streams) == 3
    assert all(stream.closed for stream in player.streams)


@pytest.mark.parametrize(
    ("stop", "status"), [("owner", "complete"), ("terminated", "interrupted")]
)
@pytest.mark.parametrize(
    "fault",
    [Moved(OTHER, tone(-6, 0.25, hz=1000)), Stall(2.0)],
    ids=["moved", "stall"],
)
def test_a_stop_during_the_pass_wins_over_moved_and_stall(
    tmp_path, fault, stop, status
):
    # The fake asks for the stop once its script is used up: during the read that
    # brings the foreign audio, or that reaches the stall deadline.
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), fault], clock, stop=stop)
    record, notices, take_dir = harness(
        tmp_path, [], clock=clock, player=player, limits=SHORT
    )
    assert (record.status, record.stop_reason) == (status, stop)
    # The owner is told that the last audio came from elsewhere and was left out.
    said = ["moved"] if isinstance(fault, Moved) else []
    assert kinds(notices) == (said if stop == "owner" else ["interrupted"])
    assert record.notices == tuple(notices)
    assert record.flags == ("no_programme",)  # not possibly truncated by a fault
    assert segment_audio(take_dir, 1) == FIRST
    assert len(record.segments) == 1 and len(player.streams) == 1  # no reconnect


@pytest.mark.parametrize("target", [OTHER, REPLUGGED, None])
def test_a_stop_as_the_stream_moves_says_so(tmp_path, target):
    audio = tone(-12, 4.0)
    script = [Audio(audio), Moved(target, FOREIGN)]
    record, notices, take_dir = harness(tmp_path, script)
    assert (record.status, record.stop_reason) == ("complete", "owner")
    [notice] = notices
    assert (notice.kind, notice.at_s) == ("moved", 4.0)
    assert "that audio was not saved" in notice.message
    assert record.flags == () and segment_audio(take_dir, 1) == audio


@pytest.mark.parametrize("stop", ["owner", "terminated"])
def test_owner_stop_during_wait_keeps_fault_reason(tmp_path, stop):
    clock = FakeClock()
    record, notices, take_dir = run(
        tmp_path,
        [Audio(FIRST), Absent(1000.0), Audio(SECOND)],
        clock=clock,
        stop_requested=lambda: stop if clock() >= 3.0 else None,
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert kinds(notices) == ["disconnected"]
    assert clock() == pytest.approx(3.5)
    assert segment_audio(take_dir, 1) == FIRST


@pytest.mark.parametrize(
    "audio,cap_s,limits,notice,ends_at",
    [
        # Cap: from first audio, established at 0.5 s.
        (FIRST, 3.0, Limits(first_audio_s=0.5), "cap_reached", 3.5),
        # Startup: from arming, while there has been no first audio.
        (FIRST, 60.0, Limits(startup_s=3.0), "startup_timeout", 3.0),
    ],
)
def test_cap_and_startup_deadline_apply_during_wait(
    tmp_path, audio, cap_s, limits, notice, ends_at
):
    clock = FakeClock()
    record, notices, _ = run(
        tmp_path,
        [Audio(audio), Absent(1000.0), Audio(SECOND)],
        clock=clock,
        cap_s=cap_s,
        limits=limits,
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert kinds(notices) == ["disconnected", notice]
    assert clock() == pytest.approx(ends_at)


def test_the_startup_deadline_does_not_restart_on_resume(tmp_path):
    clock = FakeClock()
    script = [Audio(FIRST), Absent(1.0), Audio(tone(-70, 10.0))]
    record, notices, _ = run(
        tmp_path,
        script,
        clock=clock,
        limits=Limits(startup_s=4.0),
    )
    assert record.stop_reason == "startup_timeout" and clock() == pytest.approx(4.0)
    assert kinds(notices) == ["disconnected", "resumed", "startup_timeout"]


def test_a_failed_first_open_waits_and_then_records(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST)], clock)
    player.absent_until = 2.0
    record, notices, take_dir = run(
        tmp_path, [], clock=clock, player=player, stop_requested=player.stop_requested
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["disconnected", "resumed"]
    [segment] = record.segments
    assert (segment.file, segment.gap_before_s) == ("seg-001.wav", 0.0)
    assert segment_audio(take_dir, 1) == FIRST


@pytest.mark.parametrize("error", [SourceError("odd"), OSError("no such device")])
def test_any_failed_first_open_but_busy_is_a_disconnect(tmp_path, error):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST)], clock, open_error=error)
    record, notices, _ = run(tmp_path, [], clock=clock, player=player)
    assert record.stop_reason == "disconnect" and clock() == pytest.approx(5.0)
    assert kinds(notices) == ["disconnected", "interrupted"]
    assert str(error) in notices[0].message


@pytest.mark.parametrize(
    "error",
    [PlayerBusy("held"), StreamLost("gone"), SourceError("odd"), OSError("no")],
)
def test_open_errors_during_the_wait_mean_not_back_yet(tmp_path, error):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), Lost(), Audio(SECOND)], clock)

    def sleep(seconds):
        clock.advance(seconds)
        player.open_error = None if clock() >= 3.0 else error

    def lose(notice):
        if notice.kind == "disconnected":
            player.open_error = error

    record, _, take_dir = run(
        tmp_path, [], clock=clock, player=player, sleep=sleep, notify=lose
    )
    assert record.status == "complete" and segment_audio(take_dir, 2) == SECOND


@pytest.mark.parametrize("error", [StreamLost("gone"), SourceError("x"), OSError("y")])
def test_mixer_errors_during_the_wait_mean_not_back_yet(tmp_path, error):
    clock, mixer = FakeClock(), FakeMixer()
    player = FakePlayer([Audio(FIRST), Lost(), Audio(SECOND)], clock)

    def sleep(seconds):
        clock.advance(seconds)
        mixer.error = None if clock() >= 3.0 else error

    def lose(notice):
        if notice.kind == "disconnected":
            mixer.error = error

    record, _, take_dir = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        mixer=mixer,
        sleep=sleep,
        notify=lose,
    )
    assert record.status == "complete" and segment_audio(take_dir, 2) == SECOND
    assert record.segments[1].gap_before_s > 2.0
    assert all(stream.closed for stream in player.streams)


def test_gain_restored_before_resuming(tmp_path):
    clock, log = FakeClock(), []
    early = tone(0, 0.5, hz=1000)
    script = [Audio(FIRST), Absent(2.0, back=REPLUGGED, queued=early), Audio(SECOND)]
    player = FakePlayer(script, clock, log=log)
    mixer = FakeMixer(log=log, player=player)

    def replug(notice):
        if notice.kind == "disconnected":
            mixer.db = 12.0  # what the desktop does to a re-plugged device

    record, _, take_dir = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        mixer=mixer,
        gain_db=-3.0,
        notify=replug,
    )
    assert record.status == "complete" and mixer.db == -3.0
    again = log.index(("open",), 1)
    assert log[again : again + 4] == [
        ("open",),
        ("set_db", REPLUGGED, -3.0),
        ("get_db", REPLUGGED),
        ("read", 0),
    ]
    assert segment_audio(take_dir, 2) == SECOND  # nothing from before the gain
    assert record.flags == ("gap", "no_programme")


def test_no_gain_is_left_alone_on_resume(tmp_path):
    mixer = FakeMixer()
    script = [Audio(FIRST), Lost(), Audio(SECOND)]
    record, _, _ = run(tmp_path, script, mixer=mixer, gain_db=None, limits=EVERY)
    assert record.status == "complete" and mixer.calls == []


def test_a_gain_that_cannot_be_set_is_never_resumed_on(tmp_path):
    mixer = FakeMixer()

    def spoil(notice):
        mixer.offset_db = 6.0

    script = [Audio(FIRST), Lost(), Audio(SECOND), Stall(100.0)]
    record, _, _ = run(
        tmp_path, script, mixer=mixer, notify=spoil, stop_requested=lambda: None
    )
    assert record.stop_reason == "disconnect" and len(record.segments) == 1


def turned_after(mixer, seconds, db=6.0):
    """A ``show`` that turns the input volume once, mid-take."""
    done = []

    def show(at_s, peak):
        if at_s >= seconds and not done:
            done.append(True)
            mixer.db = db

    return show


def test_gain_change_midtake_is_restored_and_flagged(tmp_path):
    mixer = FakeMixer()
    audio = tone(-12, 2.0)
    record, notices, take_dir = run(
        tmp_path,
        [Audio(audio)],
        mixer=mixer,
        limits=EVERY,
        show=turned_after(mixer, 0.5),
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert mixer.db == -6.0 and record.flags == ("gain_changed", "no_programme")
    assert kinds(notices) == ["gain_changed"] and "restored" in notices[0].message
    assert notices[0].at_s == 0.5  # at the first check, not at the end
    assert segment_audio(take_dir, 1) == audio


def test_gain_is_checked_at_segment_end(tmp_path):
    mixer = FakeMixer()
    record, notices, _ = run(
        tmp_path, [Audio(FIRST)], mixer=mixer, show=turned_after(mixer, 0.25)
    )
    assert kinds(notices) == ["gain_changed"] and mixer.db == -6.0
    assert record.status == "complete"
    assert record.flags == ("gain_changed", "no_programme")


def test_a_gain_that_stays_wrong_is_reported_once(tmp_path):
    mixer = FakeMixer()

    def stick(at_s, peak):
        mixer.offset_db = 6.0

    record, notices, _ = run(
        tmp_path, [Audio(tone(-12, 2.0))], mixer=mixer, limits=EVERY, show=stick
    )
    assert record.status == "complete" and kinds(notices) == ["gain_changed"]
    assert "could not be restored" in notices[0].message


@pytest.mark.parametrize("error", [SourceError("busy mixer"), OSError("no mixer")])
def test_an_unreadable_gain_alerts_once_and_capture_goes_on(tmp_path, error):
    mixer = FakeMixer()

    def spoil(at_s, peak):
        mixer.error = error

    audio = tone(-12, 2.0)
    record, notices, take_dir = run(
        tmp_path, [Audio(audio)], mixer=mixer, limits=EVERY, show=spoil
    )
    assert record.status == "complete" and segment_audio(take_dir, 1) == audio
    assert kinds(notices) == ["gain_changed"]
    assert "could not be checked" in notices[0].message


def test_a_player_the_mixer_lost_midtake_is_waited_for(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(tone(-12, 2.0))], clock)
    mixer = FakeMixer(player=player)
    done = []

    def replug(at_s, peak):
        if at_s >= 0.5 and not done:
            done.append(True)
            player.identity = REPLUGGED

    record, notices, _ = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        mixer=mixer,
        limits=EVERY,
        show=replug,
    )
    assert record.status == "complete" and len(record.segments) == 2
    assert kinds(notices) == ["disconnected", "resumed"]


def test_overrun_alerts_and_flags(tmp_path):
    script = [Audio(FIRST), Overrun(), Audio(tone(-12, 2.0))]
    record, notices, _ = run(tmp_path, script, limits=EVERY)
    assert record.status == "complete" and record.flags == ("overrun", "no_programme")
    assert kinds(notices) == ["overrun"] and notices[0].at_s < 2.0


def test_overrun_is_found_at_segment_end(tmp_path):
    script = [Audio(FIRST), Overrun(), Audio(SECOND), Lost(), Audio(FIRST)]
    record, notices, _ = run(tmp_path, script)
    assert kinds(notices) == ["overrun", "disconnected", "resumed"]
    assert record.flags == ("overrun", "gap", "no_programme")


def test_overruns_before_the_gain_was_verified_are_not_reported(tmp_path):
    # The drain meets these, at the first arming and again on resume.
    script = [Overrun(), Audio(FIRST), Lost(), Overrun(), Audio(SECOND)]
    record, notices, _ = run(tmp_path, script, limits=EVERY)
    assert record.status == "complete"
    assert kinds(notices) == ["disconnected", "resumed"]


def test_an_overrun_after_the_resume_drain_is_reported(tmp_path):
    # The stall item outlasts the drain, so the overrun follows the baseline.
    script = [Audio(FIRST), Lost(), Stall(0.1), Overrun(), Audio(SECOND)]
    record, notices, _ = run(tmp_path, script)
    assert kinds(notices) == ["disconnected", "resumed", "overrun"]
    assert record.flags == ("gap", "overrun", "no_programme")


def test_silent_loss_alerts_once_and_flags(tmp_path):
    first, rest = tone(-12, 1.0), tone(-12, 3.0)
    script = [Audio(first), Stall(1.5), Audio(rest)]
    record, notices, take_dir = run(tmp_path, script, limits=TIGHT)
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["dropout"] and record.flags == ("possible_dropout",)
    assert notices[0].at_s == 1.25  # with the first audio after the loss
    assert segment_audio(take_dir, 1) == first + rest


def test_silent_loss_is_found_at_segment_end(tmp_path):
    # Nothing more arrives, and the stop comes before the stall deadline.
    record, notices, _ = run(tmp_path, [Audio(FIRST), Stall(1.5)], limits=TIGHT)
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["dropout"]
    assert record.flags == ("possible_dropout", "no_programme")


def test_drift_within_tolerance_is_not_a_dropout(tmp_path):
    # 0.1 s missing in every 1.1 s: within 20 % of the time passed.
    script = [item for _ in range(4) for item in (Audio(tone(-12, 1.0)), Stall(0.1))]
    limits = Limits(dropout_jitter_s=0.05, dropout_tolerance_ppm=200_000.0)
    record, notices, _ = run(tmp_path, [*script, Audio(FIRST)], limits=limits)
    assert notices == [] and record.flags == ()


def test_late_but_complete_audio_is_not_a_dropout(tmp_path):
    # Delayed for longer than the jitter that is tolerated.
    held_up = tone(-12, 3.0)
    script = [Audio(FIRST), Stall(3.0), Late(held_up), Audio(tone(-12, 2.0))]
    record, notices, _ = run(tmp_path, script, limits=Limits())
    assert notices == [] and record.flags == ()
    assert record.segments[0].frames == round(5.5 * RATE)


def test_an_outage_between_segments_is_not_a_dropout(tmp_path):
    script = [Audio(FIRST), Absent(3.0), Audio(tone(-12, 1.0))]
    record, notices, _ = run(tmp_path, script, limits=TIGHT)
    assert kinds(notices) == ["disconnected", "resumed"]
    assert record.flags == ("gap", "no_programme")


def test_a_stall_is_not_a_dropout(tmp_path):
    script = [Audio(FIRST), Stall(2.5), Audio(SECOND)]
    limits = Limits(stall_s=2.0, dropout_jitter_s=0.5)
    _, notices, _ = run(tmp_path, script, limits=limits)
    assert kinds(notices) == ["no_frames", "resumed"]


def test_each_segment_reports_its_own_dropout(tmp_path):
    lossy = [Audio(FIRST), Stall(1.5), Audio(tone(-12, 1.5))]
    _, notices, _ = run(tmp_path, [*lossy, Lost(), *lossy], limits=TIGHT)
    assert kinds(notices) == ["dropout", "disconnected", "resumed", "dropout"]


def test_unsynced_audio_still_bars_completion_after_a_resume(tmp_path):
    clock = FakeClock()

    def fsync(descriptor):
        if 0.5 < clock() < 1.0:
            raise OSError(errno.EIO, "sync failed")
        os.fsync(descriptor)

    script = [Audio(tone(-12, 1.0)), Lost(), Audio(SECOND)]
    record, _, _ = run(
        tmp_path, script, clock=clock, limits=Limits(flush_s=0.5), fsync=fsync
    )
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert len(record.segments) == 2


def test_a_gap_is_never_negative(tmp_path):
    # Back at once, with a first chunk that no time has passed for.
    script = [Audio(FIRST), Lost(), Late(SECOND)]
    record, _, take_dir = run(tmp_path, script)
    assert record.segments[1].gap_before_s == 0.0
    assert load_take(take_dir) == record


def test_a_segment_that_cannot_be_closed_on_a_fault_is_not_resumed(tmp_path):
    clock, log = FakeClock(), []
    player = FakePlayer([Audio(FIRST), Lost(), Audio(SECOND)], clock, log=log)

    def fsync(descriptor):
        found = os.fstat(descriptor)
        if stat.S_ISREG(found.st_mode) and found.st_size > HEADER_BYTES:
            raise OSError(errno.EIO, "sync failed")
        os.fsync(descriptor)

    record, notices, take_dir = run(
        tmp_path, [], clock=clock, player=player, fsync=fsync
    )
    assert (record.status, record.stop_reason) == ("recording", None)
    assert kinds(notices) == ["disconnected", "interrupted"]
    assert "could not be synced" in notices[1].message
    assert "recording has ended" in notices[1].message
    assert log.count(("open",)) == 1 and load_take(take_dir) == record


def test_a_sync_that_fails_once_on_a_fault_still_ends_the_take(tmp_path):
    # A sync that works the second time does not prove the data is on disk.
    clock, log, failed = FakeClock(), [], []
    player = FakePlayer([Audio(FIRST), Lost(), Audio(SECOND)], clock, log=log)

    def fsync(descriptor):
        found = os.fstat(descriptor)
        holds_audio = stat.S_ISREG(found.st_mode) and found.st_size > HEADER_BYTES
        if holds_audio and not failed:
            failed.append(True)
            raise OSError(errno.EIO, "sync failed")
        os.fsync(descriptor)

    record, notices, take_dir = run(
        tmp_path, [], clock=clock, player=player, fsync=fsync
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert kinds(notices) == ["disconnected", "interrupted"]
    assert "could not be synced" in notices[1].message
    assert "sync failed" in notices[1].message
    assert "recording has ended" in notices[1].message
    assert log.count(("open",)) == 1 and load_take(take_dir) == record
    assert segment_audio(take_dir, 1) == FIRST


def test_silence_in_a_resumed_segment_is_still_monitored(tmp_path):
    script = [Audio(FIRST), Lost(), Audio(zeros(1.5))]
    _, notices, _ = run(tmp_path, script)
    assert kinds(notices) == ["disconnected", "resumed", "zeros"]


def test_the_wait_never_sleeps_a_negative_time():
    # The deadline of 1.0 passes between the last check of it and the sleep.
    times, slept = iter([0.0, 0.9, 1.2, 1.2]), []
    deps = SimpleNamespace(
        now=lambda: next(times),
        sleep=slept.append,
        stop_requested=lambda: None,
        player=SimpleNamespace(find=lambda: None),
    )
    assert wait_for_player(PLAYER, None, deps, Limits(), 1.0) is None
    assert slept == [0.0]


def test_a_stop_while_a_reopened_stream_is_silent_ends_the_wait(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), Lost(), Stall(100.0)], clock)
    record, _, _ = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        stop_requested=lambda: "owner" if clock() >= 1.5 else None,
    )
    assert record.stop_reason == "disconnect" and clock() == pytest.approx(1.5)
    assert all(stream.closed for stream in player.streams)


def gave_up_after_a_loss(tmp_path, during_wait, script=(), **options):
    """A take lost after its first audio; ``during_wait(player, clock)`` runs on.

    It runs when the loss is alerted and after each sleep of the wait.
    """
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST), Lost(), *script], clock)

    def sleep(seconds):
        clock.advance(seconds)
        during_wait(player, clock)

    def notify(notice):
        if notice.kind == "disconnected":
            during_wait(player, clock)

    record, _, _ = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        sleep=sleep,
        notify=notify,
        stop_requested=lambda: None,
        **options,
    )
    return record, record.notices[-1].message


def warned(caplog):
    return [
        entry.getMessage()
        for entry in caplog.records
        if entry.name == "spool.faults" and entry.levelname == "WARNING"
    ]


FOUND = "the player was found but could not be recorded again within 5 s: "
GONE = "the player did not come back within 5 s; the recording has ended"


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (PlayerBusy("held"), "the player is in use by another program: held"),
        (OSError("no tool"), "no tool"),
        (SourceError(), "SourceError"),
    ],
    ids=["busy", "os", "unsaid"],
)
def test_a_player_that_cannot_be_reopened_is_not_said_to_be_away(
    tmp_path, caplog, error, reason
):
    def hold(player, clock):
        player.open_error = error

    record, message = gave_up_after_a_loss(tmp_path, hold)
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert message == f"{FOUND}{reason}; the recording has ended"
    [warning] = warned(caplog)  # once, however often it was tried
    assert reason in warning


def test_a_gain_that_reads_back_wrong_is_named_as_why_the_take_ended(tmp_path, caplog):
    mixer = FakeMixer()

    def spoil(player, clock):
        mixer.offset_db = 6.0

    record, message = gave_up_after_a_loss(
        tmp_path, spoil, [Audio(SECOND)], mixer=mixer
    )
    assert record.stop_reason == "disconnect"
    assert message.startswith(f"{FOUND}the input gain reads back as 0.0 dB")
    assert len(warned(caplog)) == 1


def test_a_reopened_stream_that_stays_silent_is_not_said_to_be_away(tmp_path, caplog):
    record, message = gave_up_after_a_loss(
        tmp_path, lambda player, clock: None, [Stall(100.0)]
    )
    assert record.stop_reason == "disconnect"
    assert message.startswith(f"{FOUND}no audio that could be kept arrived")
    assert len(warned(caplog)) == 1


def test_each_new_reason_for_not_recording_again_is_warned(tmp_path, caplog):
    def hold(player, clock):
        player.open_error = PlayerBusy("first" if clock() < 2.0 else "second")

    _, message = gave_up_after_a_loss(tmp_path, hold)
    assert "second" in message and "first" not in message
    assert [text.rsplit(": ", 1)[1] for text in warned(caplog)] == ["first", "second"]


def test_a_refusal_is_forgotten_once_the_player_cannot_be_looked_for(tmp_path):
    def hold_then_fail_to_look(player, clock):
        player.open_error = PlayerBusy("held")
        find = player.find

        def look():
            if clock() >= 2.5:
                raise OSError("no tool")
            return find()

        player.find = look

    record, message = gave_up_after_a_loss(tmp_path, hold_then_fail_to_look)
    assert record.stop_reason == "disconnect"
    assert message == GONE


def test_a_lookup_that_fails_now_and_then_does_not_repeat_the_warning(
    tmp_path, caplog
):
    def hold_and_fail_every_other_look(player, clock):
        player.open_error = PlayerBusy("held")

        def look():
            if int(clock()) % 2:
                raise OSError("no tool")
            return type(player).find(player)

        player.find = look  # this runs after every sleep, so wrap only once

    gave_up_after_a_loss(tmp_path, hold_and_fail_every_other_look)
    assert len(warned(caplog)) == 1


@pytest.mark.parametrize("held_s", [0.0, 2.0], ids=["never-found", "found-then-gone"])
def test_a_player_that_is_away_is_still_said_not_to_have_come_back(tmp_path, held_s):
    def hold_then_unplug(player, clock):
        player.open_error = PlayerBusy("held")
        if clock() >= 0.5 + held_s:
            player.absent_until = 1000.0

    record, message = gave_up_after_a_loss(tmp_path, hold_then_unplug)
    assert record.stop_reason == "disconnect"
    assert message == GONE
