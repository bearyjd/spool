"""A full or failing disk during a take. Every failure here is simulated."""

import errno
import os
import stat
import wave

import pytest
from fakes import (
    RESERVE_BYTES,
    Absent,
    Audio,
    FakeClock,
    FakeMixer,
    FakePlayer,
    Lost,
    Overrun,
    Stall,
    harness,
    tone,
    zeros,
)

from spool import fsutil
from spool.limits import BYTES_PER_FRAME, RATE, Limits
from spool.reconcile import reconcile
from spool.take import load_take, save_take

HEADER_BYTES = 44
RESERVE = ".reserve"
MIB = 2**20
PLENTY, LOW, FULL = 2**40, 700 * MIB, 100 * MIB
FIRST = tone(-12, 0.5)
SECOND = tone(-20, 0.5, hz=300)
OFTEN = Limits(disk_check_s=0.5)


def kinds(notices):
    return [notice.kind for notice in notices]


def frames(pcm):
    return len(pcm) // BYTES_PER_FRAME


def audio_of(take_dir, position=1):
    """A segment's audio, read as any WAV reader would."""
    with wave.open(str(take_dir / f"seg-{position:03d}.wav")) as segment:
        return segment.readframes(segment.getnframes())


def run(tmp_path, script, *, clock=None, **options):
    clock = clock or FakeClock()
    player = options.pop("player", None) or FakePlayer(script, clock)
    return harness(tmp_path, [], clock=clock, player=player, **options)


def space(clock, *steps):
    """``free_bytes`` that is each step's value from that step's time on."""

    def free_bytes(path):
        return [free for since, free in steps if clock() >= since][-1]

    return free_bytes


def full_disk():
    return OSError(errno.ENOSPC, "No space left on device")


class Saves:
    """``save`` that fails for the calls that ``fails`` picks."""

    def __init__(self, fails, error=None):
        self.fails, self.error = fails, error or full_disk()
        self.records, self.reserve_held = [], []

    def __call__(self, take_dir, record):
        self.records.append(record)
        self.reserve_held.append((take_dir / RESERVE).exists())
        if self.fails(record, len(self.records)):
            raise self.error
        save_take(take_dir, record)


def holds_audio(descriptor):
    found = os.fstat(descriptor)
    return stat.S_ISREG(found.st_mode) and found.st_size > HEADER_BYTES


def sync_failing(times, error=None):
    """``fsync`` that fails the first ``times`` syncs of a segment with audio."""
    failed = []

    def fsync(descriptor):
        if holds_audio(descriptor) and len(failed) < times:
            failed.append(True)
            raise error or full_disk()
        os.fsync(descriptor)

    return fsync


# The reserve


def test_the_reserve_is_held_while_recording_and_removed_after(tmp_path):
    sizes = []
    take_dir = tmp_path / "002" / "takes" / "01"

    def show(*_):
        sizes.append((take_dir / RESERVE).stat().st_size)

    run(tmp_path, [Audio(FIRST)], show=show)
    assert sizes == [RESERVE_BYTES, RESERVE_BYTES]
    assert not (take_dir / RESERVE).exists()


def test_the_reserve_is_allocated_before_the_player_is_opened(tmp_path):
    clock, log = FakeClock(), []
    take_dir = tmp_path / "002" / "takes" / "01"

    class Watching(FakePlayer):
        def open(self, identity):
            log.append((take_dir / RESERVE).stat().st_blocks > 0)
            return super().open(identity)

    run(tmp_path, [], clock=clock, player=Watching([Audio(FIRST)], clock))
    assert log == [True]


@pytest.mark.parametrize(
    "script", [[Lost()], [Stall(5.0)], [OSError(errno.EIO, "bad read"), Stall(1.0)]]
)
def test_the_reserve_is_removed_however_the_take_ends(tmp_path, script):
    limits = Limits(startup_s=2.0, reconnect_s=2.0)
    _, _, take_dir = run(tmp_path, script, limits=limits)
    assert not (take_dir / RESERVE).exists()


@pytest.mark.parametrize(
    "number,reason", [(errno.ENOSPC, "disk_full"), (errno.EIO, "error")]
)
def test_a_reserve_that_cannot_be_allocated_ends_before_capture(
    tmp_path, monkeypatch, number, reason
):
    def refuse(*_):
        raise OSError(number, "cannot allocate")

    monkeypatch.setattr(os, "posix_fallocate", refuse)
    clock, mixer = FakeClock(), FakeMixer()
    player = FakePlayer([Audio(FIRST)], clock)
    record, notices, take_dir = run(
        tmp_path, [], clock=clock, player=player, mixer=mixer
    )
    assert (record.status, record.stop_reason) == ("interrupted", reason)
    assert len(notices) == 1 and "cannot allocate" in notices[0].message
    assert player.streams == [] and mixer.calls == []
    assert not (take_dir / RESERVE).exists() and load_take(take_dir) == record


# Low space


def test_low_space_alerts_then_stops(tmp_path):
    clock = FakeClock()
    free = space(clock, (0.0, PLENTY), (1.0, LOW), (3.0, FULL))
    audio = tone(-12, 5.0)
    record, notices, take_dir = run(
        tmp_path, [Audio(audio)], clock=clock, limits=OFTEN, free_bytes=free
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disk_full")
    assert kinds(notices) == ["disk_low", "disk_full"]
    assert [notice.at_s for notice in notices] == [1.25, 3.25]
    assert "700 MiB" in notices[0].message and "100 MiB" in notices[1].message
    kept = 13 * RATE // 4  # all that was read before the check that stopped it
    assert audio_of(take_dir) == audio[: kept * BYTES_PER_FRAME]
    assert record.segments[0].frames == kept
    assert not (take_dir / RESERVE).exists() and load_take(take_dir) == record


def test_free_space_is_checked_at_once_and_then_every_interval(tmp_path):
    clock, asked = FakeClock(), []
    take_dir = tmp_path / "002" / "takes" / "01"

    def free_bytes(path):
        asked.append((clock(), path))
        return PLENTY

    run(tmp_path, [Audio(tone(-12, 2.0))], clock=clock, free_bytes=free_bytes,
        limits=Limits(disk_check_s=1.0))  # fmt: skip
    assert asked == [(0.25, take_dir), (1.25, take_dir)]


def test_a_flapping_player_does_not_put_off_the_space_check(tmp_path):
    clock = FakeClock()
    script = [Audio(FIRST), Lost()] * 4
    record, _, _ = run(
        tmp_path,
        script,
        clock=clock,
        limits=Limits(disk_check_s=1.0),
        free_bytes=space(clock, (0.0, PLENTY), (1.0, FULL)),
    )
    assert record.stop_reason == "disk_full" and clock() < 2.0


@pytest.mark.parametrize(
    "free,expected",
    [
        (1024 * MIB, []),
        (1024 * MIB - 1, ["disk_low"]),
        (512 * MIB, ["disk_low"]),
        (512 * MIB - 1, ["disk_full"]),
    ],
)
def test_the_space_thresholds(tmp_path, free, expected):
    record, notices, _ = run(
        tmp_path, [Audio(tone(-12, 2.0))], limits=OFTEN, free_bytes=lambda _: free
    )
    assert kinds(notices) == expected
    assert record.stop_reason == ("disk_full" if "disk_full" in expected else "owner")


def test_low_space_is_reported_once_each_time_it_gets_low(tmp_path):
    clock = FakeClock()
    free = space(clock, (0.0, LOW), (1.5, PLENTY), (3.0, LOW))
    record, notices, _ = run(
        tmp_path, [Audio(tone(-12, 5.0))], clock=clock, limits=OFTEN, free_bytes=free
    )
    assert kinds(notices) == ["disk_low", "disk_low"]
    assert (record.status, record.stop_reason) == ("complete", "owner")


def test_space_that_cannot_be_checked_alerts_once_and_capture_goes_on(tmp_path):
    def free_bytes(path):
        raise OSError(errno.EIO, "statvfs failed")

    audio = tone(-12, 2.0)
    record, notices, take_dir = run(
        tmp_path, [Audio(audio)], limits=OFTEN, free_bytes=free_bytes
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["disk_low"] and "statvfs failed" in notices[0].message
    assert audio_of(take_dir) == audio


# ENOSPC while capturing


def failing_write(clock, after_s, error=None, partial=0):
    """``write`` that fails from ``after_s`` on, first writing ``partial`` bytes."""
    left = [partial]

    def write(descriptor, content):
        if clock() <= after_s:
            return os.write(descriptor, content)
        if left[0]:
            size, left[0] = left[0], 0
            return os.write(descriptor, content[:size])
        raise error or full_disk()

    return write


@pytest.mark.parametrize("partial", [0, 4001])
def test_enospc_on_append_keeps_audio(tmp_path, partial):
    clock = FakeClock()
    audio = tone(-12, 2.0)
    write = failing_write(clock, 0.5, partial=partial)
    record, notices, take_dir = run(tmp_path, [Audio(audio)], clock=clock, write=write)
    assert (record.status, record.stop_reason) == ("interrupted", "disk_full")
    assert kinds(notices) == ["disk_full"]
    kept = RATE // 2 + partial // BYTES_PER_FRAME
    assert record.segments[0].frames == kept
    assert audio_of(take_dir) == audio[: kept * BYTES_PER_FRAME]
    assert not (take_dir / RESERVE).exists() and load_take(take_dir) == record


def test_enospc_frees_the_reserve_before_finishing(tmp_path):
    clock, held = FakeClock(), []
    take_dir = tmp_path / "002" / "takes" / "01"
    saves = Saves(lambda record, call: False)

    def fsync(descriptor):
        held.append((clock() > 0.5, (take_dir / RESERVE).exists()))
        os.fsync(descriptor)

    run(tmp_path, [Audio(tone(-12, 2.0))], clock=clock, save=saves, fsync=fsync,
        write=failing_write(clock, 0.5), limits=Limits(flush_s=100.0))  # fmt: skip
    assert [there for finishing, there in held if finishing] == [False, False]
    assert saves.reserve_held == [True, False]


@pytest.mark.parametrize("resumed", [False, True])
def test_enospc_while_creating_a_segment_ends_disk_full(tmp_path, resumed):
    clock = FakeClock()
    script = [Audio(FIRST), Lost(), Audio(SECOND)] if resumed else [Audio(FIRST)]
    after_s = 0.5 if resumed else -1.0
    record, notices, take_dir = run(
        tmp_path, script, clock=clock, write=failing_write(clock, after_s)
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disk_full")
    assert kinds(notices)[-1] == "disk_full"
    assert len(record.segments) == int(resumed)
    assert sorted(path.name for path in take_dir.glob("seg-*")) == [
        segment.file for segment in record.segments
    ]
    assert load_take(take_dir) == record


def test_enospc_syncing_appended_audio_ends_disk_full(tmp_path):
    audio = tone(-12, 2.0)
    record, notices, take_dir = run(
        tmp_path, [Audio(audio)], limits=Limits(flush_s=0.5), fsync=sync_failing(1)
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disk_full")
    assert kinds(notices) == ["disk_full"]
    kept = audio_of(take_dir)
    assert kept and kept == audio[: len(kept)]  # every chunk is in the file once
    assert record.segments[0].frames == frames(kept)


def test_other_oserror_ends_interrupted_with_alert(tmp_path):
    clock = FakeClock()
    write = failing_write(clock, 0.5, error=OSError(errno.EIO, "I/O error"))
    audio = tone(-12, 2.0)
    record, notices, take_dir = run(tmp_path, [Audio(audio)], clock=clock, write=write)
    assert (record.status, record.stop_reason) == ("interrupted", "error")
    assert kinds(notices) == ["interrupted"] and "I/O error" in notices[0].message
    assert audio_of(take_dir) == audio[: RATE // 2 * BYTES_PER_FRAME]
    assert not (take_dir / RESERVE).exists() and load_take(take_dir) == record


# Failures while a segment is closed


def test_enospc_while_closing_segment(tmp_path):
    audio = tone(-12, 1.0)
    record, notices, take_dir = run(
        tmp_path, [Audio(audio)], limits=Limits(flush_s=100.0), fsync=sync_failing(1)
    )
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert kinds(notices) == ["disk_full", "interrupted"]
    assert record.flags == ("possibly_truncated", "no_programme")
    assert "could not be synced" in notices[1].message
    assert record.segments[0].frames == frames(audio) and audio_of(take_dir) == audio
    assert not (take_dir / RESERVE).exists() and load_take(take_dir) == record


def test_a_close_that_fails_once_for_another_reason_is_tried_again(tmp_path):
    error = OSError(errno.EIO, "sync failed")
    record, notices, take_dir = run(
        tmp_path,
        [Audio(FIRST)],
        limits=Limits(flush_s=100.0),
        fsync=sync_failing(1, error),
    )
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert kinds(notices) == ["interrupted"] and audio_of(take_dir) == FIRST
    assert load_take(take_dir) == record


def test_enospc_every_time_the_segment_closes_leaves_it_for_recovery(tmp_path):
    record, notices, take_dir = run(
        tmp_path,
        [Audio(FIRST)],
        limits=Limits(flush_s=100.0),
        fsync=sync_failing(99),
    )
    assert (record.status, record.stop_reason) == ("recording", None)
    assert kinds(notices) == ["disk_full", "interrupted"]
    assert record.flags == ("no_programme",)
    assert not (take_dir / RESERVE).exists() and load_take(take_dir) == record
    [(_, recovered)] = reconcile(tmp_path)
    assert recovered.segments[0].frames == frames(FIRST)
    assert recovered.flags == ("no_programme", "possibly_truncated")


def test_a_close_that_raises_something_unexpected_once_is_tried_again(
    tmp_path, caplog
):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST)], clock)
    record, notices, take_dir = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        limits=Limits(flush_s=100.0),
        fsync=sync_failing(1, RuntimeError("a bug in sync")),
    )
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert kinds(notices) == ["interrupted"]
    assert "could not be synced" in notices[0].message
    assert "a bug in sync" in notices[0].message
    assert "Traceback" in caplog.text and "a bug in sync" in caplog.text
    assert record.segments[0].frames == frames(FIRST) and audio_of(take_dir) == FIRST
    assert player.streams[0].closed and not (take_dir / RESERVE).exists()
    assert load_take(take_dir) == record


def test_a_close_that_always_raises_something_unexpected_is_left_for_recovery(
    tmp_path, caplog
):
    clock = FakeClock()
    player = FakePlayer([Audio(FIRST)], clock)
    record, notices, take_dir = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        limits=Limits(flush_s=100.0),
        fsync=sync_failing(99, RuntimeError("a bug in sync")),
    )
    assert (record.status, record.stop_reason) == ("recording", None)
    assert kinds(notices) == ["interrupted"]
    assert "could not be synced" in notices[0].message
    assert "Traceback" in caplog.text
    assert "left for recovery" in caplog.text
    assert player.streams[0].closed and not (take_dir / RESERVE).exists()
    assert load_take(take_dir) == record
    [(_, recovered)] = reconcile(tmp_path)
    assert recovered.segments[0].frames == frames(FIRST)


def test_enospc_closing_the_segment_on_a_fault_keeps_the_faults_reason(tmp_path):
    clock, log = FakeClock(), []
    player = FakePlayer([Audio(FIRST), Lost(), Audio(SECOND)], clock, log=log)
    record, notices, take_dir = run(
        tmp_path,
        [],
        clock=clock,
        player=player,
        limits=Limits(flush_s=100.0),
        fsync=sync_failing(1),
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert kinds(notices) == ["disconnected", "disk_full", "interrupted"]
    assert log.count(("open",)) == 1 and audio_of(take_dir) == FIRST


# Failures while the record is saved


def final(record, call):
    return record.status != "recording"


def test_enospc_while_saving_final_state(tmp_path):
    failed = []

    def once(record, call):
        if final(record, call) and not failed:
            failed.append(True)
            return True
        return False

    saves = Saves(once)
    record, notices, take_dir = run(tmp_path, [Audio(FIRST)], save=saves)
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert kinds(notices) == ["disk_full"] and record.notices == tuple(notices)
    assert record.flags == ("no_programme", "possibly_truncated")
    assert saves.reserve_held[-2:] == [False, False]  # freed, then tried again
    assert audio_of(take_dir) == FIRST and load_take(take_dir) == record


def test_a_final_save_that_fails_once_for_another_reason_is_tried_again(tmp_path):
    failed = []

    def once(record, call):
        if final(record, call) and not failed:
            failed.append(True)
            return True
        return False

    saves = Saves(once, OSError(errno.EIO, "save failed"))
    record, notices, take_dir = run(tmp_path, [Audio(FIRST)], save=saves)
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert kinds(notices) == ["interrupted"] and "save failed" in notices[0].message
    assert load_take(take_dir) == record


@pytest.mark.parametrize(
    "error", [full_disk(), OSError(errno.EIO, "gone"), ValueError("a bug")]
)
def test_persistent_save_failure_is_recovered_later(tmp_path, error):
    saves = Saves(lambda record, call: call > 1, error)
    notices = []
    audio = tone(-12, 1.0)
    with pytest.raises(type(error)):
        run(tmp_path, [Audio(audio)], save=saves, notify=notices.append)
    take_dir = tmp_path / "002" / "takes" / "01"
    assert "recovered at the next start" in notices[-1].message
    assert load_take(take_dir).status == "recording"
    assert not (take_dir / RESERVE).exists()
    [(_, recovered)] = reconcile(tmp_path)
    assert (recovered.status, recovered.stop_reason) == ("interrupted", "killed")
    assert recovered.segments[0].frames == frames(audio)
    assert audio_of(take_dir) == audio


class SavesOnceThenNot:
    """``save`` whose first final record lands but is reported as failed.

    Nothing is written after that; ``then`` is done to the take's folder instead.
    """

    def __init__(self, then=lambda take_dir: None):
        self.then, self.landed = then, False

    def __call__(self, take_dir, record):
        if record.status == "recording":
            save_take(take_dir, record)
            return
        if not self.landed:
            self.landed = True
            save_take(take_dir, record)
        else:
            self.then(take_dir)
        raise OSError(errno.EIO, "save failed")


def failed_final_saves(tmp_path, **options):
    """The last alert of a take whose final record cannot be saved, and its folder."""
    notices = []
    with pytest.raises(OSError, match="save failed|sync failed"):
        run(tmp_path, [Audio(FIRST)], notify=notices.append, **options)
    return notices[-1].message, tmp_path / "002" / "takes" / "01"


def test_a_record_left_complete_is_not_said_to_be_recovered(tmp_path):
    message, take_dir = failed_final_saves(tmp_path, save=SavesOnceThenNot())
    assert load_take(take_dir).status == "complete"
    assert "the record on disk reads complete and could not be updated" in message
    assert "recovered" not in message and "audio is kept" in message


def test_a_folder_sync_that_fails_after_the_replace_is_not_called_unfinished(
    tmp_path, monkeypatch
):
    fsync_dir = fsutil.fsync_dir

    def broken(path, *args):
        record = path / "take.json"
        if record.exists() and load_take(path).status != "recording":
            raise OSError(errno.EIO, "sync failed")
        fsync_dir(path, *args)

    monkeypatch.setattr(fsutil, "fsync_dir", broken)
    message, take_dir = failed_final_saves(tmp_path)
    assert load_take(take_dir).status == "interrupted"
    assert "the record on disk reads interrupted and could not be updated" in message
    assert "recovered" not in message


def test_a_record_that_cannot_be_read_back_points_to_status(tmp_path):
    def damage(take_dir):
        (take_dir / "take.json").write_text("not a record")

    saves = SavesOnceThenNot(damage)
    message, _ = failed_final_saves(tmp_path, save=saves)
    assert "check `spool status`" in message and "save failed" in message
    assert "recovered" not in message


def alert_save(kind):
    """Picks the first save that holds a notice of ``kind``."""
    seen = []

    def fails(record, call):
        if not seen and kind in [notice.kind for notice in record.notices]:
            seen.append(call)
            return True
        return False

    return fails


def test_enospc_saving_an_alert_ends_disk_full_and_keeps_every_notice(tmp_path):
    script = [Audio(tone(-12, 0.5)), Audio(zeros(2.0))]
    saves = Saves(alert_save("zeros"))
    record, notices, take_dir = run(tmp_path, script, save=saves)
    assert (record.status, record.stop_reason) == ("interrupted", "disk_full")
    assert kinds(notices) == ["zeros", "disk_full"]
    assert record.notices == tuple(notices) and load_take(take_dir) == record


def test_a_failed_save_of_an_alert_does_not_end_the_take(tmp_path):
    error = OSError(errno.EIO, "save failed")
    mixer = FakeMixer()
    clock = FakeClock()

    def show(seconds, peak):
        if seconds == 0.75:
            mixer.db = 0.0  # changed by another program

    # The overrun and the gain notice come from one check.
    script = [Audio(FIRST), Overrun(), Audio(tone(-12, 1.0))]
    record, notices, take_dir = run(
        tmp_path,
        script,
        clock=clock,
        mixer=mixer,
        show=show,
        limits=OFTEN,
        save=Saves(alert_save("overrun"), error),
    )
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert kinds(notices) == ["overrun", "interrupted", "gain_changed"]
    assert "could not be saved" in notices[1].message
    assert record.notices == tuple(notices) and load_take(take_dir) == record
    assert record.segments[0].frames == frames(FIRST) + RATE


def test_saves_that_keep_failing_are_reported_once(tmp_path):
    def fails(record, call):
        return call > 1 and record.status == "recording"

    saves = Saves(fails, OSError(errno.EIO, "save failed"))
    script = [Audio(FIRST), Lost(), Audio(SECOND)]
    record, notices, _ = run(tmp_path, script, save=saves)
    # The segment of the resumed audio cannot be listed, so the take ends there.
    assert kinds(notices) == [
        "disconnected", "interrupted", "resumed", "interrupted",
    ]  # fmt: skip
    assert record.stop_reason == "error"


def test_a_failed_save_of_the_unsynced_notice_does_not_end_the_take(tmp_path):
    clock = FakeClock()

    def fsync(descriptor):
        if 0.5 < clock() < 1.0:
            raise OSError(errno.EIO, "sync failed")
        os.fsync(descriptor)

    audio = tone(-12, 2.0)
    record, notices, take_dir = run(
        tmp_path,
        [Audio(audio)],
        clock=clock,
        fsync=fsync,
        limits=Limits(flush_s=0.5),
        save=Saves(alert_save("interrupted"), OSError(errno.EIO, "save failed")),
    )
    assert (record.status, record.stop_reason) == ("interrupted", "owner")
    assert kinds(notices) == ["interrupted", "interrupted"]
    assert audio_of(take_dir) == audio and load_take(take_dir) == record


def test_a_failed_save_during_recovery_keeps_notices_and_resumes(tmp_path):
    mixer = FakeMixer()

    def show(*_):
        mixer.db = 0.0  # found by the check at the segment's end

    saves = Saves(alert_save("gain_changed"), OSError(errno.EIO, "save failed"))
    script = [Audio(tone(-12, 0.25)), Lost(), Audio(SECOND)]
    record, notices, take_dir = run(
        tmp_path, script, save=saves, mixer=mixer, show=show
    )
    assert kinds(notices)[:4] == [
        "gain_changed", "interrupted", "disconnected", "resumed",
    ]  # fmt: skip
    assert (record.status, record.stop_reason) == ("complete", "owner")
    assert record.notices == tuple(notices) and load_take(take_dir) == record
    assert len(record.segments) == 2


def test_enospc_saving_during_recovery_ends_with_the_faults_reason(tmp_path):
    clock, log = FakeClock(), []
    player = FakePlayer([Audio(FIRST), Absent(2.0), Audio(SECOND)], clock, log=log)
    saves = Saves(alert_save("disconnected"))
    record, notices, take_dir = run(
        tmp_path, [], clock=clock, player=player, save=saves
    )
    assert (record.status, record.stop_reason) == ("interrupted", "disconnect")
    assert kinds(notices) == ["disconnected", "disk_full"]
    assert clock() == 0.5 and log.count(("open",)) == 1  # no wait on a full disk
    assert record.notices == tuple(notices) and load_take(take_dir) == record
