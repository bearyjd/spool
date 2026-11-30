"""The capture loop and its stop rules, on a fake clock, player and mixer."""

import errno
import math
import os
import stat
from dataclasses import replace

import numpy as np
import pytest
from fakes import (
    PLAYER,
    Audio,
    FakeClock,
    FakeMixer,
    FakePlayer,
    FakeStream,
    Lost,
    Moved,
    Stall,
    harness,
    tone,
)

from spool.audio.base import PlayerBusy, StreamLost
from spool.levels import to_frames
from spool.limits import BYTES_PER_FRAME, RATE, Limits
from spool.monitor import Monitor
from spool.repeat import RepeatDetector, RepeatParams
from spool.take import load_take, save_take

HEADER_BYTES = 44
OTHER = replace(PLAYER, serial="SN0002")
REPLUGGED = replace(PLAYER, instance="1/9")
QUICK = Limits(startup_s=100.0, first_audio_s=0.5)
GIVE_UP = Limits(reconnect_s=5.0, stall_s=2.0)  # a short wait for a lost player
REPEAT = RepeatParams(
    step_s=0.05, probe_s=1.0, search_s=2.0, earliest_s=2.0, every_s=0.25,
    threshold=0.9, confirmations=2, offset_tolerance_s=0.1,
)  # fmt: skip


def recorded(take_dir):
    """The audio bytes of the take's only segment."""
    return (take_dir / "seg-001.wav").read_bytes()[HEADER_BYTES:]


def kinds(notices):
    return [notice.kind for notice in notices]


def pattern(seconds):
    """A tone whose loudness has a shape that the repeat check can recognise."""
    levels = np.random.default_rng(7).uniform(-35, -10, round(seconds / 0.05))
    return b"".join(tone(level, 0.05) for level in levels)


def assert_saved(take_dir, record):
    assert load_take(take_dir) == record


def test_owner_stop_completes_with_exact_audio(tmp_path):
    first, second = tone(-12, 1.0), tone(-20, 0.6, hz=300)
    clock = FakeClock()
    player = FakePlayer([Audio(first), Audio(second)], clock)
    record, notices, take_dir = harness(tmp_path, [], clock=clock, player=player)
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert recorded(take_dir) == first + second
    [segment] = record.segments
    assert (segment.file, segment.gap_before_s) == ("seg-001.wav", 0.0)
    assert segment.frames == len(first + second) // BYTES_PER_FRAME
    assert notices == [] and record.flags == ("no_programme",)
    assert [stream.closed for stream in player.streams] == [True]
    assert_saved(take_dir, record)


def test_show_gets_take_time_and_peak(tmp_path):
    shown = []
    harness(tmp_path, [Audio(tone(-12, 0.5))], show=lambda *args: shown.append(args))
    assert [seconds for seconds, _ in shown] == [0.25, 0.5]
    assert shown[-1][1] == pytest.approx(-12, abs=0.1)


def test_record_gains_the_segment_with_the_first_accepted_bytes(tmp_path):
    saved = []

    def save(take_dir, record):
        size = (take_dir / "seg-001.wav").stat().st_size
        saved.append((record.status, record.segments, size))
        save_take(take_dir, record)

    harness(tmp_path, [Stall(1.0), Audio(tone(-12, 0.5))], save=save)
    status, [segment], size = saved[0]
    assert (status, segment.file, segment.frames) == ("recording", "seg-001.wav", 0)
    assert size == HEADER_BYTES  # saved before the first chunk is appended


def test_complete_is_saved_only_after_segment_is_durable(tmp_path):
    events = []

    def fsync(descriptor):
        found = os.fstat(descriptor)
        is_folder = stat.S_ISDIR(found.st_mode)
        events.append("folder" if is_folder else ("file", found.st_size))
        os.fsync(descriptor)

    def save(take_dir, record):
        events.append(("save", record.status))
        save_take(take_dir, record)

    audio = tone(-12, 0.5)
    limits = Limits(flush_s=1000.0)
    harness(tmp_path, [Audio(audio)], limits=limits, fsync=fsync, save=save)
    assert events == [
        ("file", HEADER_BYTES),
        "folder",
        ("save", "recording"),
        ("file", HEADER_BYTES + len(audio)),
        "folder",
        ("save", "complete"),
    ]


def test_a_stall_never_leaves_audio_unsynced(tmp_path):
    clock, synced = FakeClock(), []

    def fsync(descriptor):
        synced.append((clock(), os.fstat(descriptor).st_size))
        os.fsync(descriptor)

    audio = tone(-12, 0.5)
    script = [Audio(audio), Stall(3.0)]
    limits = Limits(flush_s=1.0)
    harness(tmp_path, script, clock=clock, limits=limits, fsync=fsync)
    assert (1.25, HEADER_BYTES + len(audio)) in synced  # during the stall


def test_startup_timeout_without_audio(tmp_path):
    clock = FakeClock()
    limits = Limits(startup_s=2.0)
    record, notices, take_dir = harness(
        tmp_path, [Stall(5.0)], clock=clock, limits=limits
    )
    assert (record.status, record.stop_reason) == ("interrupted", "startup_timeout")
    assert kinds(notices) == ["startup_timeout"] and record.notices == tuple(notices)
    assert record.segments == () and clock() == 2.0
    assert_saved(take_dir, record)


def test_startup_timeout_keeps_the_quiet_audio(tmp_path):
    quiet = tone(-70, 2.0)
    limits = Limits(startup_s=2.0)
    record, _, take_dir = harness(tmp_path, [Audio(quiet), Audio(quiet)], limits=limits)
    assert record.stop_reason == "startup_timeout"
    assert recorded(take_dir) == quiet


def test_startup_timer_runs_from_arming(tmp_path):
    clock = FakeClock(500.0)
    record, _, _ = harness(
        tmp_path, [Stall(5.0)], clock=clock, limits=Limits(startup_s=2.0)
    )
    assert record.stop_reason == "startup_timeout" and clock() == 502.0


def test_enter_confirms_play_and_starts_cap(tmp_path):
    clock = FakeClock()
    record, notices, _ = harness(
        tmp_path,
        [Audio(tone(-70, 8.0))],
        clock=clock,
        cap_s=2.0,
        limits=Limits(startup_s=2.0),
        play_confirmed=lambda: clock() >= 1.0,
    )
    assert (record.status, record.stop_reason) == ("complete", "cap")
    assert clock() == 3.0 and record.segments[0].frames == 3 * RATE
    assert kinds(notices) == ["cap_reached"]
    # Confirming play is not hearing it.
    assert record.flags == ("possibly_truncated", "no_programme")


def test_waiting_does_not_count_against_cap(tmp_path):
    clock = FakeClock()
    record, _, _ = harness(
        tmp_path,
        [Stall(5.0), Audio(tone(-20, 8.0))],
        clock=clock,
        cap_s=4.0,
        limits=Limits(startup_s=100.0, first_audio_s=1.0),
    )
    assert record.stop_reason == "cap"
    assert clock() == 10.0 and record.segments[0].frames == 5 * RATE


def test_cap_completes_and_flags_possibly_truncated(tmp_path):
    audio = tone(-20, 4.0)
    record, notices, take_dir = harness(
        tmp_path, [Audio(audio)], cap_s=1.0, limits=QUICK
    )
    assert (record.status, record.stop_reason) == ("complete", "cap")
    assert record.flags == ("possibly_truncated",)
    assert kinds(notices) == ["cap_reached"] and notices[0].at_s == 1.5
    assert recorded(take_dir) == audio[: round(1.5 * RATE) * BYTES_PER_FRAME]


def test_silence_and_repeat_alert_but_keep_recording(tmp_path):
    waiting = tone(-70, 3.0)  # longer than REPEAT.search_s
    side = pattern(2.5)
    audio = waiting + side * 3 + tone(-70, 3.0)
    limits = replace(QUICK, silence_s=2.0)
    record, notices, take_dir = harness(
        tmp_path, [Audio(audio)], limits=limits, repeat=REPEAT
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["repeat", "silence"]
    assert record.notices == tuple(notices)
    assert recorded(take_dir) == audio


def test_repeat_time_is_take_time_after_a_long_wait(tmp_path):
    waiting = tone(-70, 3.0)
    audio = waiting + pattern(2.5) * 3
    _, notices, _ = harness(tmp_path, [Audio(audio)], limits=QUICK, repeat=REPEAT)
    # First audio is established by the second loud chunk, 3.25 s into the take.
    start = round(3.25 * RATE) * BYTES_PER_FRAME
    alone = RepeatDetector(REPEAT).feed(to_frames(audio[start:]))
    [repeat] = [notice for notice in notices if notice.kind == "repeat"]
    assert repeat.at_s == pytest.approx(alone.at_s + 3.25)


def test_clipping_keeps_recording_and_flags(tmp_path):
    audio = tone(-20, 0.5) + tone(0, 0.5) + tone(-20, 0.5)
    record, notices, take_dir = harness(tmp_path, [Audio(audio)])
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert record.flags == ("clipping", "no_programme")
    assert kinds(notices) == ["clipping"]
    assert recorded(take_dir) == audio
    assert_saved(take_dir, record)


def test_stop_wins_over_stream_loss(tmp_path):
    # Taking the last item makes the fake ask for a stop, so the stop appears
    # while the read that raises is under way.
    record, notices, _ = harness(tmp_path, [Audio(tone(-12, 0.5)), Lost()])
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert notices == []


@pytest.mark.parametrize(
    "kind,reason,notice",
    [
        ("disconnect", "disconnect", "disconnected"),
        ("stall", "stall", "no_frames"),
        ("restart", "disconnect", "disconnected"),
        ("error", "disconnect", "disconnected"),
    ],
)
def test_stream_loss_interrupts_and_keeps_audio(tmp_path, kind, reason, notice):
    audio = tone(-12, 0.5)
    script = [Audio(audio), Lost(kind), Stall(100.0)]  # the player records no more
    record, notices, take_dir = harness(
        tmp_path, script, limits=GIVE_UP, stop_requested=lambda: None
    )
    assert (record.status, record.stop_reason) == ("interrupted", reason)
    assert kinds(notices) == [notice, "interrupted"]
    assert "possibly_truncated" in record.flags
    assert recorded(take_dir) == audio


def test_terminated_is_interrupted(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(tone(-12, 0.5))], clock, stop="terminated")
    record, notices, take_dir = harness(tmp_path, [], clock=clock, player=player)
    assert (record.status, record.stop_reason) == ("interrupted", "terminated")
    assert kinds(notices) == ["interrupted"]
    assert recorded(take_dir) == tone(-12, 0.5)


@pytest.mark.parametrize("stop", ["owner", "cap"])
def test_a_take_without_audio_never_completes(tmp_path, stop):
    script = [] if stop == "owner" else [Stall(5.0)]
    record, _, take_dir = harness(
        tmp_path, script, cap_s=1.0, play_confirmed=lambda: True
    )
    assert (record.status, record.stop_reason) == ("interrupted", stop)
    assert record.segments == ()
    assert_saved(take_dir, record)


def test_stream_is_opened_and_gain_verified_before_any_read(tmp_path):
    clock, log = FakeClock(), []
    player = FakePlayer([Audio(tone(-12, 0.25))], clock, log=log)
    mixer = FakeMixer(log=log)
    harness(tmp_path, [], clock=clock, player=player, mixer=mixer, gain_db=-3.0)
    assert log == [
        ("open",),
        ("set_db", PLAYER, -3.0),
        ("get_db", PLAYER),
        ("read", 0),  # nothing was waiting
        ("read", 0.25),
        ("get_db", PLAYER),  # checked again at the segment's end
    ]


def test_gain_is_set_on_the_instance_that_was_opened(tmp_path):
    clock, mixer = FakeClock(), FakeMixer()
    player = FakePlayer([Audio(tone(-12, 0.25))], clock, identity=REPLUGGED)
    record, _, _ = harness(tmp_path, [], clock=clock, player=player, mixer=mixer)
    assert record.status == "complete"
    assert {call[1] for call in mixer.calls} == {REPLUGGED}


def test_busy_on_open_touches_no_mixer(tmp_path):
    clock, mixer = FakeClock(), FakeMixer()
    player = FakePlayer([Audio(tone(-12, 0.5))], clock, open_error=PlayerBusy("held"))
    record, notices, take_dir = harness(
        tmp_path, [], clock=clock, player=player, mixer=mixer
    )
    assert (record.status, record.stop_reason) == ("interrupted", "error")
    assert mixer.calls == [] and record.segments == ()
    assert kinds(notices) == ["interrupted"] and "held" in notices[0].message
    assert "in use by another program" in notices[0].message
    assert "failed" not in notices[0].message
    assert_saved(take_dir, record)


def test_player_gone_at_open_is_a_disconnect(tmp_path):
    clock = FakeClock()
    player = FakePlayer([Audio(b"")], clock, open_error=StreamLost("gone"))
    record, _, _ = harness(tmp_path, [], clock=clock, player=player)
    assert record.stop_reason == "disconnect"


def test_another_player_is_refused_before_the_mixer(tmp_path):
    clock, mixer = FakeClock(), FakeMixer()
    player = FakePlayer([Audio(tone(-12, 0.5))], clock, identity=OTHER)
    record, notices, take_dir = harness(
        tmp_path, [], clock=clock, player=player, mixer=mixer
    )
    assert (record.status, record.stop_reason) == ("interrupted", "moved")
    assert mixer.calls == [] and kinds(notices) == ["moved", "interrupted"]
    assert not (take_dir / "seg-001.wav").exists()
    [stream] = player.streams  # and it is not opened while waiting
    assert stream.closed


@pytest.mark.parametrize("target", [OTHER, REPLUGGED, None])
def test_moved_audio_never_reaches_the_master(tmp_path, target):
    audio, foreign = tone(-12, 0.5), tone(-6, 0.25, hz=1000)
    script = [Audio(audio), Moved(target, foreign), Stall(100.0)]
    record, notices, take_dir = harness(
        tmp_path, script, limits=GIVE_UP, stop_requested=lambda: None
    )
    assert (record.status, record.stop_reason) == ("interrupted", "moved")
    assert kinds(notices) == ["moved", "interrupted"] and recorded(take_dir) == audio


@pytest.mark.parametrize("offset", [1.5, -1.5, math.nan])
def test_gain_that_does_not_read_back_ends_the_take(tmp_path, offset):
    clock, log = FakeClock(), []
    player = FakePlayer([Audio(tone(-12, 0.5))], clock, log=log)
    record, notices, _ = harness(
        tmp_path,
        [],
        clock=clock,
        player=player,
        mixer=FakeMixer(offset_db=offset),
        gain_db=0.0,
    )
    assert (record.status, record.stop_reason) == ("interrupted", "error")
    assert kinds(notices) == ["gain_changed"] and record.segments == ()
    assert "read" not in [entry[0] for entry in log]


@pytest.mark.parametrize("offset", [1.0, -1.0])
def test_gain_within_tolerance_records(tmp_path, offset):
    mixer = FakeMixer(offset_db=offset)
    record, notices, _ = harness(
        tmp_path, [Audio(tone(-12, 0.5))], mixer=mixer, gain_db=0.0
    )
    assert record.status == "complete" and notices == [] and record.gain_db == 0.0


def test_no_gain_leaves_the_mixer_alone(tmp_path):
    mixer = FakeMixer()
    record, _, _ = harness(tmp_path, [Audio(tone(-12, 0.5))], mixer=mixer, gain_db=None)
    assert record.status == "complete" and mixer.calls == []


def test_audio_queued_before_the_gain_is_verified_is_discarded(tmp_path):
    clock, log = FakeClock(), []
    early, audio = tone(0, 0.5, hz=1000), tone(-12, 0.5)
    player = FakePlayer([Audio(audio)], clock, log=log, queued=early)
    mixer = FakeMixer(log=log)
    record, notices, take_dir = harness(
        tmp_path, [], clock=clock, player=player, mixer=mixer
    )
    assert recorded(take_dir) == audio
    assert record.segments[0].frames == len(audio) // BYTES_PER_FRAME
    assert record.status == "complete" and notices == []
    assert record.flags == ("no_programme",)
    reads = [entry[1] for entry in log if entry[0] == "read"]
    assert reads == [0] * 5 + [0.25] * 2  # four queued chunks, then none left
    assert [entry[0] for entry in log[:3]] == ["open", "set_db", "get_db"]


def test_a_source_that_keeps_capturing_is_drained(tmp_path):
    clock, log = FakeClock(), []
    early, audio = tone(0, 0.5, hz=1000), tone(-12, 0.5)
    live = tone(-20, 1.5, hz=300)  # outlasts DRAIN_LIMIT_S if the drain chases it
    player = FakePlayer([Audio(audio)], clock, log=log, queued=early, live=live)
    record, notices, take_dir = harness(tmp_path, [], clock=clock, player=player)
    assert record.status == "complete" and notices == []
    # What arrived during the drain is after the verified gain, so it is kept.
    assert recorded(take_dir) == live[: len(early)] + audio
    reads = [entry[1] for entry in log if entry[0] == "read"]
    assert reads == [0] * 5 + [0.25] * 6


def test_without_a_gain_queued_audio_is_kept(tmp_path):
    early, audio = tone(-20, 0.5, hz=300), tone(-12, 0.5)
    clock = FakeClock()
    player = FakePlayer([Audio(audio)], clock, queued=early)
    _, _, take_dir = harness(tmp_path, [], clock=clock, player=player, gain_db=None)
    assert recorded(take_dir) == early + audio


class FloodedStream(FakeStream):
    """Audio is always waiting, however often it is read."""

    def read(self, timeout_s: float) -> bytes:
        self._player.clock.advance(0.125)
        return tone(-12, 0.125)


class FloodedPlayer(FakePlayer):
    def open(self, identity):
        return FloodedStream(self)


@pytest.mark.parametrize(
    "stop,reason,kind",
    [(None, "error", "interrupted"), ("owner", "owner", None)],
)
def test_a_backlog_that_never_ends_stops_the_take(tmp_path, stop, reason, kind):
    clock = FakeClock()
    player = FloodedPlayer([], clock)
    record, notices, take_dir = harness(
        tmp_path, [], clock=clock, player=player, stop_requested=lambda: stop
    )
    assert (record.status, record.stop_reason) == ("interrupted", reason)
    assert kinds(notices) == ([kind] if kind else [])
    assert record.segments == () and not (take_dir / "seg-001.wav").exists()
    assert clock() == 1.0
    assert_saved(take_dir, record)


@pytest.mark.parametrize(
    "failure,reason",
    [(Lost(), "disconnect"), (OSError(errno.EIO, "bad read"), "error")],
)
@pytest.mark.parametrize("stopping", [False, True])
def test_failed_discard_ends_the_take(tmp_path, failure, reason, stopping):
    # The failure is met by the first read, the one that discards.
    script = [failure] if stopping else [failure, Stall(1.0)]
    record, _, _ = harness(tmp_path, script)
    expected = "owner" if stopping else reason
    assert (record.status, record.stop_reason) == ("interrupted", expected)
    assert record.segments == ()


@pytest.mark.parametrize(
    "error,reason", [(StreamLost("gone"), "disconnect"), (OSError("no"), "error")]
)
def test_mixer_failure_ends_the_take(tmp_path, error, reason):
    mixer = FakeMixer(error=error)
    record, _, _ = harness(tmp_path, [Audio(tone(-12, 0.5))], mixer=mixer)
    assert (record.status, record.stop_reason) == ("interrupted", reason)


def test_read_oserror_ends_the_take_with_an_alert(tmp_path):
    script = [Audio(tone(-12, 0.5)), OSError(errno.EIO, "bad read"), Stall(1.0)]
    record, notices, take_dir = harness(tmp_path, script)
    assert record.stop_reason == "error" and kinds(notices) == ["interrupted"]
    assert recorded(take_dir) == tone(-12, 0.5)


@pytest.mark.parametrize("error", [BrokenPipeError(), ValueError("closed file")])
def test_terminal_errors_never_end_a_take(tmp_path, error):
    def broken(*_):
        raise error

    audio = tone(0, 1.0)
    record, _, take_dir = harness(tmp_path, [Audio(audio)], show=broken, notify=broken)
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(record.notices) == ["clipping"] and recorded(take_dir) == audio


def test_failed_sync_alerts_once_and_the_take_is_not_complete(tmp_path):
    clock = FakeClock()

    def fsync(descriptor):
        if 0.5 < clock() < 2.0:  # not while the segment is made
            raise OSError(errno.EIO, "sync failed")
        os.fsync(descriptor)

    audio = tone(-12, 3.0)
    record, notices, take_dir = harness(
        tmp_path,
        [Audio(audio)],
        clock=clock,
        limits=Limits(flush_s=0.5),
        fsync=fsync,
    )
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert kinds(notices) == ["interrupted"]
    assert recorded(take_dir) == audio  # appended once, and capture went on
    assert_saved(take_dir, record)


def test_failed_write_ends_the_take_and_keeps_audio(tmp_path):
    clock = FakeClock()

    def write(descriptor, content):
        if clock() > 0.5:
            raise OSError(errno.EIO, "write failed")
        return os.write(descriptor, content)

    audio = tone(-12, 2.0)
    record, notices, take_dir = harness(
        tmp_path, [Audio(audio)], clock=clock, write=write
    )
    assert (record.status, record.stop_reason) == ("interrupted", "error")
    assert kinds(notices) == ["interrupted"]
    assert recorded(take_dir) == audio[: RATE // 2 * BYTES_PER_FRAME]
    assert record.segments[0].frames == RATE // 2


def test_failed_save_during_capture_ends_the_take(tmp_path):
    calls = []

    def save(take_dir, record):
        calls.append(record.status)
        if len(calls) == 1:
            raise OSError(errno.EIO, "save failed")
        save_take(take_dir, record)

    record, notices, take_dir = harness(tmp_path, [Audio(tone(-12, 0.5))], save=save)
    assert record.stop_reason == "error" and kinds(notices) == ["interrupted"]
    assert_saved(take_dir, record)


def test_unfinished_segment_leaves_the_take_for_recovery(tmp_path):
    def fsync(descriptor):
        found = os.fstat(descriptor)
        if stat.S_ISREG(found.st_mode) and found.st_size > HEADER_BYTES:
            raise OSError(errno.EIO, "sync failed")
        os.fsync(descriptor)

    record, notices, take_dir = harness(tmp_path, [Audio(tone(-12, 0.5))], fsync=fsync)
    assert (record.status, record.stop_reason) == ("recording", None)
    assert kinds(notices) == ["interrupted"]
    assert_saved(take_dir, record)


def test_unexpected_error_ends_the_take_with_an_alert(tmp_path, caplog):
    clock = FakeClock()
    audio = tone(-12, 0.5)
    player = FakePlayer([Audio(audio), Stall(1.0)], clock)

    def show(*_):
        raise RuntimeError("a bug")

    record, notices, take_dir = harness(
        tmp_path, [], clock=clock, player=player, show=show
    )
    assert (record.status, record.stop_reason) == ("interrupted", "error")
    assert kinds(notices) == ["interrupted"] and "a bug" in notices[0].message
    assert "a bug" in caplog.text and "Traceback" in caplog.text
    assert recorded(take_dir) == audio[: len(audio) // 2]
    assert record.segments[0].frames == RATE // 4
    assert player.streams[0].closed and not (take_dir / ".reserve").exists()
    assert_saved(take_dir, record)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(1)])
def test_an_exit_during_capture_finishes_the_take_and_goes_on(tmp_path, error):
    clock = FakeClock()
    player = FakePlayer([Audio(tone(-12, 0.5)), error, Stall(1.0)], clock)
    with pytest.raises(type(error)):
        harness(tmp_path, [], clock=clock, player=player)
    take_dir = tmp_path / "002" / "takes" / "01"
    record = load_take(take_dir)
    assert (record.status, record.stop_reason) == ("interrupted", "terminated")
    assert record.segments[0].frames == RATE // 2
    assert player.streams[0].closed and not (take_dir / ".reserve").exists()


class BrokenCountStream(FakeStream):
    """Its overrun count fails once capture has read from it."""

    def overruns(self):
        if self._player.clock() > 0:
            raise RuntimeError("a broken count")
        return 0


class BrokenCountPlayer(FakePlayer):
    def open(self, identity):
        return BrokenCountStream(self)


@pytest.mark.parametrize("script", [[], [Lost(), Stall(1.0)]])
def test_unexpected_error_in_the_end_checks_ends_the_take(tmp_path, script):
    clock = FakeClock()
    player = BrokenCountPlayer([Audio(tone(-12, 0.5)), *script], clock)
    record, notices, take_dir = harness(tmp_path, [], clock=clock, player=player)
    assert (record.status, record.stop_reason) == ("interrupted", "error")
    assert kinds(notices) == ["interrupted"]
    assert "a broken count" in notices[0].message
    assert record.segments[0].frames == RATE // 2
    assert_saved(take_dir, record)


def test_a_notifier_that_breaks_never_escapes_the_take(tmp_path, caplog):
    def notify(notice):
        raise RuntimeError("no notifier")

    record, _, take_dir = harness(tmp_path, [Audio(tone(0, 1.0))], notify=notify)
    assert (record.status, record.stop_reason) == ("interrupted", "error")
    assert "no notifier" in caplog.text
    assert_saved(take_dir, record)


def test_an_unexpected_close_error_does_not_lose_the_result(tmp_path, caplog):
    clock = FakeClock()
    error = RuntimeError("odd close")
    player = FakePlayer([Audio(tone(-12, 0.5))], clock, close_error=error)
    record, _, _ = harness(tmp_path, [], clock=clock, player=player)
    assert record.status == "complete" and "odd close" in caplog.text


def test_failing_stream_close_does_not_lose_the_result(tmp_path, caplog):
    clock = FakeClock()
    player = FakePlayer([Audio(tone(-12, 0.5))], clock, close_error=StreamLost("gone"))
    record, _, _ = harness(tmp_path, [], clock=clock, player=player)
    assert record.status == "complete" and "gone" in caplog.text


def clipped_at_the_end(seconds):
    """A quiet tone whose last sample but one is at full scale."""
    frames = to_frames(tone(-20, seconds)).copy()
    frames[-2, 0] = 32767
    return frames.tobytes()


def test_clipping_in_the_last_partial_block_flags_the_take(tmp_path):
    first, tail = tone(-12, 0.5), clipped_at_the_end(0.1)
    record, notices, take_dir = harness(tmp_path, [Audio(first), Audio(tail)])
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert record.flags == ("clipping", "no_programme")
    assert kinds(notices) == ["clipping"] and record.notices == tuple(notices)
    assert notices[0].at_s == pytest.approx(0.6)
    assert recorded(take_dir) == first + tail
    assert_saved(take_dir, record)


def test_a_failed_check_of_the_last_audio_keeps_the_stop_reason(
    tmp_path, monkeypatch, caplog
):
    def broken(monitor):
        raise RuntimeError("a bug")

    monkeypatch.setattr(Monitor, "finish", broken)
    record, notices, take_dir = harness(tmp_path, [Audio(tone(-12, 0.6))])
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert notices == []
    assert "end of the audio could not be checked" in caplog.text
    assert_saved(take_dir, record)
