import fcntl
import os
import subprocess
import sys
from pathlib import Path

import pytest

from spool import lock as lock_module
from spool.library import LibraryError
from spool.lock import LOCK_FILE, Busy, RecordingLock, active_take, is_live

HOLDER = """
import sys, time
from pathlib import Path
from spool.lock import RecordingLock

held = RecordingLock.acquire(Path(sys.argv[1]))
held.describe("002", 1)
print("ready", flush=True)
time.sleep(60)
"""
SOURCE = Path(lock_module.__file__).parents[1]


@pytest.fixture
def no_wait(monkeypatch):
    """Record the retry pauses without taking them."""
    pauses = []
    monkeypatch.setattr(lock_module.time, "sleep", pauses.append)
    return pauses


@pytest.fixture(autouse=True)
def tapes(tmp_path):
    """The tape folders that a recorder here may describe."""
    for number in ("002", "003"):
        (tmp_path / number).mkdir()


def make_take(root, tape="002", take="01"):
    folder = root / tape / "takes" / take
    folder.mkdir(parents=True)
    return folder


def stale_description(root, tape="002", take=1):
    """What a recorder that died has left: a whole, true description."""
    with RecordingLock.acquire(root) as held:
        held.describe(tape, take)
    assert (root / LOCK_FILE).read_bytes() != b""


def test_second_lock_is_busy(tmp_path, no_wait):
    with RecordingLock.acquire(tmp_path), pytest.raises(Busy):
        RecordingLock.acquire(tmp_path)
    assert sum(no_wait) == pytest.approx(0.5)


def test_lock_is_free_after_the_with_block(tmp_path):
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
    assert active_take(tmp_path) is None
    RecordingLock.acquire(tmp_path).release()


def test_lock_is_released_when_the_block_raises(tmp_path):
    with pytest.raises(RuntimeError), RecordingLock.acquire(tmp_path):
        raise RuntimeError("boom")
    RecordingLock.acquire(tmp_path).release()


def test_release_may_be_repeated_and_ends_describing(tmp_path):
    held = RecordingLock.acquire(tmp_path)
    held.release()
    held.release()
    with pytest.raises(ValueError, match="released"):
        held.describe("002", 1)


def test_active_take_is_what_the_holder_described(tmp_path):
    with RecordingLock.acquire(tmp_path) as held:
        assert active_take(tmp_path) is None  # held, nothing described yet
        held.describe("002", 12)
        assert active_take(tmp_path) == ("002", 12)
        held.describe("003", 1)  # a shorter description leaves nothing behind
        assert active_take(tmp_path) == ("003", 1)


def test_probing_does_not_create_the_lock_file(tmp_path):
    before = sorted(tmp_path.iterdir())
    assert active_take(tmp_path) is None
    assert active_take(tmp_path / "no-library") is None
    assert sorted(tmp_path.iterdir()) == before


def test_acquire_clears_an_old_description(tmp_path):
    stale_description(tmp_path)
    with RecordingLock.acquire(tmp_path):
        assert (tmp_path / LOCK_FILE).read_bytes() == b""
        assert active_take(tmp_path) is None


@pytest.mark.parametrize(
    "content", [b"{", b"[1]", b"{}", b"\xff",
                b'{"tape": 2, "take": 1, "dev": 1, "ino": 2}',
                b'{"tape": "002", "take": "1", "dev": 1, "ino": 2}',
                b'{"tape": "002", "take": 1, "dev": "1", "ino": 2}',
                b'{"tape": "002", "take": 1, "dev": 1, "ino": true}',
                b'{"tape": "002", "take": 1}'],
)  # fmt: skip
def test_unreadable_description_names_no_take(tmp_path, content):
    with RecordingLock.acquire(tmp_path):
        (tmp_path / LOCK_FILE).write_bytes(content)
        assert active_take(tmp_path) is None


def test_the_live_take_is_known_by_its_folder_not_its_name(tmp_path):
    make_take(tmp_path)
    make_take(tmp_path, take="03")
    (tmp_path / "002" / "takes" / "02").symlink_to("01")
    (tmp_path / "003").rmdir()
    (tmp_path / "003").symlink_to("002")
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        for tape, take in (("002", "01"), ("002", "02"), ("003", "01"), ("003", "02")):
            assert is_live(tmp_path, tmp_path / tape / "takes" / take)
        assert not is_live(tmp_path, tmp_path / "002" / "takes" / "03")
        assert not is_live(tmp_path, tmp_path / "003" / "takes" / "03")


@pytest.mark.parametrize("tape,take", [("002", 2), ("003", 1)])
def test_no_take_is_live_before_the_described_folder_exists(tmp_path, tape, take):
    folder = make_take(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe(tape, take)
        assert not is_live(tmp_path, folder)


def test_no_take_is_live_when_nobody_records(tmp_path):
    folder = make_take(tmp_path)
    stale_description(tmp_path)
    assert not is_live(tmp_path, folder)


def test_a_tape_that_does_not_exist_cannot_be_described(tmp_path):
    with RecordingLock.acquire(tmp_path) as held:
        with pytest.raises(FileNotFoundError):
            held.describe("009", 1)
        assert active_take(tmp_path) is None


def test_renaming_the_tape_folder_leaves_the_take_live(tmp_path):
    make_take(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        (tmp_path / "002").rename(tmp_path / "005")
        assert is_live(tmp_path, tmp_path / "005" / "takes" / "01")


def test_a_new_folder_under_the_old_name_is_not_the_live_take(tmp_path):
    make_take(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        (tmp_path / "002").rename(tmp_path / "005")
        impostor = make_take(tmp_path)
        assert not is_live(tmp_path, impostor)
        assert is_live(tmp_path, tmp_path / "005" / "takes" / "01")


@pytest.mark.parametrize("then", ["removed", "pointed elsewhere"])
def test_changing_the_alias_it_was_described_by_leaves_the_take_live(tmp_path, then):
    folder = make_take(tmp_path)
    (tmp_path / "004").symlink_to("002")
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("004", 1)
        (tmp_path / "004").unlink()
        if then == "pointed elsewhere":
            other = make_take(tmp_path, "003")
            (tmp_path / "004").symlink_to("003")
            assert not is_live(tmp_path, other)
        assert is_live(tmp_path, folder)


def test_a_link_from_another_tape_reaches_the_live_take(tmp_path):
    make_take(tmp_path)
    (tmp_path / "003" / "takes").mkdir()
    (tmp_path / "003" / "takes" / "01").symlink_to("../../002/takes/01")
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        assert is_live(tmp_path, tmp_path / "003" / "takes" / "01")


def test_a_takes_folder_kept_elsewhere_is_still_live(tmp_path):
    (tmp_path / "store" / "01").mkdir(parents=True)
    (tmp_path / "002" / "takes").symlink_to("../store")
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        assert is_live(tmp_path, tmp_path / "002" / "takes" / "01")


def probe(path):
    """Hold the lock the way ``active_take`` does while it looks."""
    descriptor = os.open(path, os.O_RDONLY | os.O_CREAT, 0o666)
    fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    return descriptor


def test_acquire_waits_out_a_passing_probe(tmp_path, monkeypatch):
    descriptor = probe(tmp_path / LOCK_FILE)
    monkeypatch.setattr(lock_module.time, "sleep", lambda _: os.close(descriptor))
    RecordingLock.acquire(tmp_path).release()


def test_two_probes_do_not_mistake_each_other_for_a_recorder(tmp_path):
    stale_description(tmp_path)  # left by a dead recorder
    descriptor = probe(tmp_path / LOCK_FILE)
    try:
        assert active_take(tmp_path) is None
    finally:
        os.close(descriptor)


def test_lock_of_dead_process_is_free(tmp_path, no_wait):
    child = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(tmp_path)],
        stdout=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(SOURCE)},
    )
    try:
        assert child.stdout.readline() == b"ready\n"
        assert active_take(tmp_path) == ("002", 1)
        with pytest.raises(Busy):
            RecordingLock.acquire(tmp_path)
    finally:
        child.kill()
        child.wait()
        child.stdout.close()
    assert (tmp_path / LOCK_FILE).read_bytes() != b""  # the description is stale
    assert active_take(tmp_path) is None
    RecordingLock.acquire(tmp_path).release()


def test_symlinked_lock_file_is_refused_and_left_alone(tmp_path):
    target = tmp_path / "precious"
    target.write_text("keep me")
    (tmp_path / LOCK_FILE).symlink_to(target)
    with pytest.raises(OSError):
        RecordingLock.acquire(tmp_path)
    with pytest.raises(OSError):
        active_take(tmp_path)
    assert target.read_text() == "keep me"


def test_a_hard_linked_lock_file_is_refused_and_left_alone(tmp_path):
    master = tmp_path / "seg-001.wav"
    master.write_bytes(b"a master")
    os.link(master, tmp_path / LOCK_FILE)
    with pytest.raises(OSError, match="hard link"):
        RecordingLock.acquire(tmp_path)
    with pytest.raises(OSError, match="hard link"):
        active_take(tmp_path)
    assert master.read_bytes() == b"a master"


def test_a_lock_file_that_is_a_fifo_is_refused_without_waiting(tmp_path, deadline):
    os.mkfifo(tmp_path / LOCK_FILE)
    with pytest.raises(OSError, match="not a regular file"):
        active_take(tmp_path)
    with pytest.raises(OSError, match="not a regular file"):
        RecordingLock.acquire(tmp_path)


def test_library_inside_a_checkout_is_refused(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "spool"\n')
    with pytest.raises(LibraryError):
        RecordingLock.acquire(tmp_path)
    assert not (tmp_path / LOCK_FILE).exists()
