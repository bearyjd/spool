"""A take being recorded is live however its folder is reached."""

import errno
import fcntl
import os
import stat

import pytest
from recording import TAKE, Rig
from takes import make_tape

from spool import lock as lock_module
from spool import record_cmd
from spool.faults import RESERVE_FILE
from spool.limits import RATE
from spool.lock import RecordingLock
from spool.reconcile import reconcile
from spool.take import RECORD_FILE, save_take
from spool.wav import find_stale_header

LOOK_AT_READ = 8  # two seconds into the take


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def look_mid_take(rig, root):
    """Run recovery on ``root`` during the take; return what it left behind.

    Nothing is asserted there: the recorder would take that for its own failure.
    """
    seen = []
    take_dir = rig.tape / "takes" / "01"

    def on_read(number, reads):
        if (number, reads) == (TAKE, LOOK_AT_READ):
            recovered = reconcile(root, report=lambda message: None)
            reserve = (take_dir / RESERVE_FILE).exists()
            seen.append((recovered, rig.take().status, reserve))
        rig.stop_in_take(number, reads)

    rig.player.on_read = on_read
    return seen


def check_untouched_and_complete(rig, seen, status):
    assert seen == [((), "recording", True)]
    record = rig.take()
    assert (status, record.status, record.flags) == (0, "complete", ())
    (segment,) = record.segments
    path = rig.tape / "takes" / "01" / segment.file
    assert find_stale_header(path) is None
    assert segment.frames > LOOK_AT_READ * RATE // 4


def tape_link(root, tape):
    (root / "002").symlink_to(tape)


def take_link(root, tape):
    (make_tape(root) / "takes" / "01").symlink_to(tape / "takes" / "01")


@pytest.mark.parametrize("link", [tape_link, take_link])
def test_recovery_from_another_library_leaves_the_live_take_alone(
    rig, tmp_path, link
):
    other = tmp_path / "other"
    other.mkdir()
    link(other, rig.tape)
    seen = look_mid_take(rig, other)
    check_untouched_and_complete(rig, seen, rig.record())


def repoint(link, target):
    link.unlink()
    link.symlink_to(target)


def test_repointing_a_tape_link_at_the_prompt_leaves_the_take_live(rig):
    make_tape(rig.library, "003")
    (rig.library / "004").symlink_to("002")
    rig.on_ask = lambda prompt: repoint(rig.library / "004", "003")
    seen = look_mid_take(rig, rig.library)
    check_untouched_and_complete(rig, seen, rig.record("004"))


def test_repointing_the_library_link_at_the_prompt_leaves_the_take_live(
    rig, tmp_path
):
    real, other = rig.library, tmp_path / "other"
    make_tape(other)
    link = tmp_path / "library"
    link.symlink_to(real)
    rig.library = link
    rig.on_ask = lambda prompt: repoint(link, other)
    seen = look_mid_take(rig, real)
    check_untouched_and_complete(rig, seen, rig.record())


def held(folder):
    """Whether a shared lock on the folder is refused, as to one who looks."""
    descriptor = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)
    return False


def test_the_take_folder_is_locked_from_before_its_record_until_after(
    rig, monkeypatch
):
    seen = []

    def checked(take_dir, record):
        seen.append((held(take_dir), (take_dir / RECORD_FILE).exists()))
        save_take(take_dir, record)

    monkeypatch.setattr(record_cmd, "save_take", checked)
    assert rig.record() == 0
    assert seen == [(True, False)]
    assert not held(rig.tape / "takes" / "01")


def unlockable_folders(monkeypatch, number=errno.ENOLCK):
    """A filesystem on which files can be locked but folders cannot."""
    flock = fcntl.flock

    def refuse(descriptor, operation):
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError(number, os.strerror(number))
        return flock(descriptor, operation)

    monkeypatch.setattr(lock_module.fcntl, "flock", refuse)


@pytest.mark.parametrize("number", [errno.ENOLCK, errno.EBADF, errno.EOPNOTSUPP])
def test_a_take_folder_that_cannot_be_locked_refuses_to_record(
    rig, monkeypatch, number
):
    unlockable_folders(monkeypatch, number)
    assert rig.record() == 1
    assert "take folder cannot be locked" in rig.said()
    assert len(rig.player.streams) == 2  # the take's stream was never opened
    folder = rig.tape / "takes" / "01"
    assert list(folder.iterdir()) == []  # no record, so nothing claims a take
    RecordingLock.acquire(rig.library).release()


def test_a_take_whose_save_failed_is_recovered_afterwards(rig, monkeypatch):
    def unfinished(take_dir, record, *args):
        return record

    monkeypatch.setattr(record_cmd, "run_take", unfinished)
    assert rig.record() == 2
    ((_, record),) = reconcile(rig.library)
    assert record == rig.take()
    assert record.status == "interrupted"
