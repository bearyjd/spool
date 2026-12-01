import errno
import os
from dataclasses import replace
from pathlib import Path

import pytest
from takes import (
    HEADER_BYTES,
    NESTING_DEPTHS,
    damage,
    dead_take,
    finished_segment,
    make_tape,
    nest_calibration,
    pcm,
    snapshot,
    unfinished_segment,
)

from spool import reconcile as reconcile_module
from spool.faults import RESERVE_FILE
from spool.lock import RecordingLock
from spool.notice import Notice
from spool.reconcile import reconcile, recover_and_warn
from spool.take import (
    RECORD_FILE,
    Segment,
    TakeRecord,
    create_take_dir,
    load_take,
    save_take,
    segment_name,
)
from spool.wav import find_stale_header


@pytest.fixture
def reports():
    return []


def run(root, reports, **kwargs):
    return reconcile(root, report=reports.append, **kwargs)


def audio_of(path):
    return path.read_bytes()[HEADER_BYTES:]


def test_dead_take_recovers_as_interrupted(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path), frames=4800)
    segment = folder / "seg-001.wav"
    with segment.open("ab") as file:
        file.write(b"\x01")  # a frame cut off in the middle

    recovered = run(tmp_path, reports)

    record = load_take(folder)
    assert recovered == (("002", record),)
    assert (record.status, record.stop_reason) == ("interrupted", "killed")
    assert record.flags == ("possibly_truncated",)
    assert record.segments == (Segment("seg-001.wav", 4800, 0.0),)
    assert audio_of(segment) == pcm(4800)
    assert find_stale_header(segment) is None
    assert [(n.kind, n.at_s) for n in record.notices] == [("interrupted", 0.1)]
    assert reports == []


def test_a_take_is_recovered_only_once(tmp_path, reports):
    dead_take(make_tape(tmp_path))
    assert len(run(tmp_path, reports)) == 1
    before = snapshot(tmp_path)
    assert run(tmp_path, reports) == ()
    assert snapshot(tmp_path) == before


def test_recovery_keeps_what_the_record_already_held(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path))
    clipping = Notice("clipping", 0.5, "loud")
    save_take(
        folder,
        replace(
            load_take(folder), gain_db=-6.0, notices=(clipping,), flags=("clipping",)
        ),
    )
    ((_, record),) = run(tmp_path, reports)
    assert record.gain_db == -6.0
    assert record.notices[0] == clipping
    assert record.flags == ("clipping", "possibly_truncated")


def test_reconcile_leaves_live_take_alone(tmp_path, reports):
    tape = make_tape(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        dead_take(tape)
        before = snapshot(tmp_path)
        assert run(tmp_path, reports) == ()
        assert snapshot(tmp_path) == before


def test_other_takes_are_recovered_while_one_is_live(tmp_path, reports):
    first, second = make_tape(tmp_path, "001"), make_tape(tmp_path, "002")
    dead_take(first, 1)
    dead_take(second, 1)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 2)
        dead_take(second, 2)
        recovered = run(tmp_path, reports)
    assert [(tape, r.number) for tape, r in recovered] == [("001", 1), ("002", 1)]
    assert load_take(second / "takes" / "02").status == "recording"


def alias_tape(root):
    (root / "003").symlink_to("002")


def alias_tape_by_full_path(root):
    (root / "001").symlink_to(root / "002")


def alias_take(root):
    (root / "002" / "takes" / "02").symlink_to("01")


def alias_takes_folder(root):
    (root / "003").mkdir()
    (root / "003" / "state").write_text('{"version": 1}')
    (root / "003" / "takes").symlink_to("../002/takes")


ALIASES = (alias_tape, alias_tape_by_full_path, alias_take, alias_takes_folder)


@pytest.mark.parametrize("make_alias", ALIASES)
def test_no_alias_lets_the_live_take_be_recovered(tmp_path, reports, make_alias):
    tape = make_tape(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        folder = dead_take(tape)
        with (folder / "seg-001.wav").open("ab") as file:
            file.write(b"\x01")  # the recorder is in the middle of a frame
        make_alias(tmp_path)
        before = snapshot(tmp_path)
        assert run(tmp_path, reports) == ()
        assert snapshot(tmp_path) == before
    assert reports == []


def test_take_described_by_an_alias_is_left_alone(tmp_path, reports):
    tape = make_tape(tmp_path)
    alias_tape(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("003", 1)
        dead_take(tape)
        before = snapshot(tmp_path)
        assert run(tmp_path, reports) == ()
        assert snapshot(tmp_path) == before


@pytest.mark.parametrize("make_alias", ALIASES)
def test_dead_take_with_an_alias_is_recovered_once(tmp_path, reports, make_alias):
    dead_take(make_tape(tmp_path))
    make_alias(tmp_path)
    assert len(run(tmp_path, reports)) == 1
    assert reports == []


def test_renaming_the_tape_mid_recording_leaves_the_live_take_alone(tmp_path, reports):
    tape = make_tape(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        dead_take(tape)
        tape.rename(tmp_path / "007")
        before = snapshot(tmp_path)
        assert run(tmp_path, reports) == ()
        assert snapshot(tmp_path) == before
    assert reports == []


def test_dead_take_is_recovered_before_the_next_has_a_folder(tmp_path, reports):
    dead_take(make_tape(tmp_path))
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 2)
        assert len(run(tmp_path, reports)) == 1
    assert reports == []


@pytest.mark.parametrize("depth", NESTING_DEPTHS)
def test_deeply_nested_record_never_crashes_reconcile(tmp_path, reports, depth):
    tape = make_tape(tmp_path)
    nest_calibration(dead_take(tape, 1), depth)
    dead_take(tape, 2)
    recovered = [record.number for _, record in run(tmp_path, reports)]
    assert recovered in ([2], [1, 2])
    assert len(reports) == 2 - len(recovered)


def test_unwritable_text_in_a_record_is_reported_and_left_alone(tmp_path, reports):
    tape = make_tape(tmp_path)
    bad = dead_take(tape, 1)
    notice = {"kind": "zeros", "at_s": 0, "message": "\udce9"}
    damage(bad, notices=[notice])
    dead_take(tape, 2)
    before = snapshot(bad)

    recovered = run(tmp_path, reports)

    assert [record.number for _, record in recovered] == [2]
    assert snapshot(bad) == before
    assert len(reports) == 1
    reports[0].encode("utf-8")


def test_take_started_during_reconcile_is_left_alone(tmp_path, monkeypatch, reports):
    """A recorder starts just as reconcile reads the take's record."""
    folder = create_take_dir(make_tape(tmp_path), 1)
    held, before = [], {}

    def start_then_load(take_dir):
        if not held:
            held.append(RecordingLock.acquire(tmp_path))
            held[0].describe("002", 1)
            save_take(folder, TakeRecord(1, "recorded", "recording"))
            unfinished_segment(folder, 1, 100)
            before.update(snapshot(tmp_path))
        return load_take(take_dir)

    monkeypatch.setattr(reconcile_module, "load_take", start_then_load)
    try:
        assert run(tmp_path, reports) == ()
        assert snapshot(tmp_path) == before
    finally:
        held[0].release()


def test_take_saved_between_load_and_check_is_left_alone(
    tmp_path, monkeypatch, reports
):
    folder = dead_take(make_tape(tmp_path))
    saved = {}

    def finish_then_answer(root, take_dir):
        record = replace(load_take(folder), status="complete", stop_reason="owner")
        save_take(folder, record)
        saved.update(snapshot(tmp_path))
        return False  # the recorder has already released the lock

    monkeypatch.setattr(reconcile_module, "is_live", finish_then_answer)
    assert run(tmp_path, reports) == ()
    assert snapshot(tmp_path) == saved


def test_reconcile_finds_segment_missing_from_record(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path), frames=100)
    unfinished_segment(folder, 2, 200)

    ((_, record),) = run(tmp_path, reports)

    assert record.segments == (
        Segment("seg-001.wav", 100, 0.0),
        Segment("seg-002.wav", 200, None),
    )
    assert record.flags == ("gap", "possibly_truncated")
    assert audio_of(folder / "seg-002.wav") == pcm(200)


def test_first_segment_missing_from_record_has_no_gap(tmp_path, reports):
    folder = create_take_dir(make_tape(tmp_path), 1)
    save_take(folder, TakeRecord(1, "recorded", "recording"))
    unfinished_segment(folder, 1, 100)

    ((_, record),) = run(tmp_path, reports)

    assert record.segments == (Segment("seg-001.wav", 100, 0.0),)
    assert record.flags == ("possibly_truncated",)


def test_unlisted_segments_are_added_in_number_order(tmp_path, reports):
    folder = create_take_dir(make_tape(tmp_path), 1)
    save_take(folder, TakeRecord(1, "recorded", "recording"))
    for position in (1000, 999):
        unfinished_segment(folder, position, 10)
    (folder / "seg-001.wav.old").write_bytes(b"not a segment")

    ((_, record),) = run(tmp_path, reports)

    assert [s.file for s in record.segments] == [segment_name(999), segment_name(1000)]


def test_listed_gaps_and_closed_segments_are_kept(tmp_path, reports):
    folder = create_take_dir(make_tape(tmp_path), 1)
    first = finished_segment(folder, 1, 100)
    second = Segment(segment_name(2), 0, 1.5)
    save_take(folder, TakeRecord(1, "recorded", "recording", segments=(first, second)))
    unfinished_segment(folder, 2, 50)
    closed = (folder / "seg-001.wav").read_bytes()

    ((_, record),) = run(tmp_path, reports)

    assert record.segments == (first, Segment("seg-002.wav", 50, 1.5))
    assert (folder / "seg-001.wav").read_bytes() == closed


def test_take_without_audio_recovers_as_interrupted(tmp_path, reports):
    folder = create_take_dir(make_tape(tmp_path), 1)
    save_take(folder, TakeRecord(1, "recorded", "recording"))
    ((_, record),) = run(tmp_path, reports)
    assert (record.status, record.segments) == ("interrupted", ())


@pytest.mark.parametrize(
    "status,reason", [("complete", "owner"), ("interrupted", "stall")]
)
def test_reconcile_never_touches_complete_take(tmp_path, reports, status, reason):
    """Not even segments whose headers look unfinished."""
    folder = dead_take(make_tape(tmp_path))
    save_take(folder, replace(load_take(folder), status=status, stop_reason=reason))
    unfinished_segment(folder, 2, 100)
    before = snapshot(tmp_path)
    assert run(tmp_path, reports) == ()
    assert snapshot(tmp_path) == before
    assert reports == []


def test_corrupt_record_is_reported_and_left_alone(tmp_path, reports):
    tape = make_tape(tmp_path)
    bad = dead_take(tape, 1)
    (bad / RECORD_FILE).write_text("{half")
    dead_take(tape, 2)
    before = snapshot(bad)

    recovered = run(tmp_path, reports)

    assert [r.number for _, r in recovered] == [2]
    assert snapshot(bad) == before
    assert len(reports) == 1 and "002" in reports[0] and "01" in reports[0]


def test_unreadable_record_is_reported(tmp_path, reports):
    folder = create_take_dir(make_tape(tmp_path), 1)
    (folder / RECORD_FILE).mkdir()
    assert run(tmp_path, reports) == ()
    assert len(reports) == 1


def test_take_folder_without_record_is_left_alone(tmp_path, reports):
    folder = create_take_dir(make_tape(tmp_path), 1)
    unfinished_segment(folder, 1, 100)
    before = snapshot(tmp_path)
    assert run(tmp_path, reports) == ()
    assert snapshot(tmp_path) == before


def three_segment_take(root):
    """A dead take: one closed segment, one open, and a third left to the test."""
    folder = create_take_dir(make_tape(root), 1)
    listed = (
        finished_segment(folder, 1, 100),
        Segment(segment_name(2), 0, 1.5),
        Segment(segment_name(3), 0, None),
    )
    save_take(folder, TakeRecord(1, "recorded", "recording", segments=listed))
    unfinished_segment(folder, 2, 200)
    return folder


def check_recovered_around(folder, record, frames, bad):
    """The take ended as killed, with every segment but the ``bad`` one finished."""
    assert load_take(folder) == record
    assert (record.status, record.stop_reason) == ("interrupted", "killed")
    assert "possibly_truncated" in record.flags
    assert [s.file for s in record.segments] == [segment_name(n) for n in (1, 2, 3)]
    assert [s.frames for s in record.segments] == frames
    for segment in record.segments:
        if segment.file != bad:
            assert audio_of(folder / segment.file) == pcm(segment.frames)
            assert find_stale_header(folder / segment.file) is None
    assert any(bad in notice.message for notice in record.notices)


@pytest.mark.parametrize("content", [b"", b"RIFF", b"not a segment " * 10])
def test_dead_take_with_a_bad_last_segment_is_recovered(tmp_path, reports, content):
    """Such as the empty file a power cut leaves while a segment is being made."""
    folder = three_segment_take(tmp_path)
    (folder / "seg-003.wav").write_bytes(content)

    ((_, record),) = run(tmp_path, reports)

    check_recovered_around(folder, record, [100, 200, 0], "seg-003.wav")
    assert [s.gap_before_s for s in record.segments] == [0.0, 1.5, None]
    assert (folder / "seg-003.wav").read_bytes() == content
    assert len(reports) == 1
    assert "tape 002 take 01" in reports[0] and "seg-003.wav" in reports[0]
    assert run(tmp_path, reports) == ()


@pytest.mark.parametrize("position", [1, 2, 3])
def test_missing_segment_does_not_hold_the_take(tmp_path, reports, position):
    folder = three_segment_take(tmp_path)
    unfinished_segment(folder, 3, 50)
    missing = segment_name(position)
    (folder / missing).unlink()

    ((_, record),) = run(tmp_path, reports)

    frames = [0 if n == position else size for n, size in enumerate((100, 200, 50), 1)]
    check_recovered_around(folder, record, frames, missing)
    assert not (folder / missing).exists()
    assert len(reports) == 1 and missing in reports[0]


def test_bad_unlisted_segment_gets_an_entry(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path), frames=100)
    (folder / "seg-002.wav").write_bytes(b"")

    ((_, record),) = run(tmp_path, reports)

    assert record.segments == (
        Segment("seg-001.wav", 100, 0.0),
        Segment("seg-002.wav", 0, None),
    )
    assert record.flags == ("gap", "possibly_truncated")
    assert (folder / "seg-002.wav").read_bytes() == b""
    assert len(reports) == 1


@pytest.mark.parametrize("kind", ["link", "folder"])
def test_segment_that_is_not_a_file_is_never_opened(tmp_path, reports, kind):
    elsewhere = unfinished_segment(tmp_path, 1, 100)
    folder = create_take_dir(make_tape(tmp_path), 1)
    save_take(folder, TakeRecord(1, "recorded", "recording"))
    if kind == "link":
        (folder / "seg-001.wav").symlink_to(elsewhere)
    else:
        (folder / "seg-001.wav").mkdir()
    before = elsewhere.read_bytes()

    ((_, record),) = run(tmp_path, reports)

    assert record.segments == (Segment("seg-001.wav", 0, 0.0),)
    assert elsewhere.read_bytes() == before
    assert len(reports) == 1 and "seg-001.wav" in reports[0]


@pytest.mark.parametrize("step", ["looking", "patching"])
def test_oserror_on_one_segment_leaves_the_take_to_retry(
    tmp_path, monkeypatch, reports, step
):
    folder = three_segment_take(tmp_path)
    unfinished_segment(folder, 3, 50)
    record = (folder / RECORD_FILE).read_bytes()
    owner, name = {
        "looking": (Path, "lstat"),
        "patching": (reconcile_module, "recover_wav"),
    }[step]
    original = getattr(owner, name)

    def failing(path, *args, **kwargs):
        if path.name == "seg-002.wav":
            raise OSError(errno.EIO, "Input/output error")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, failing)
        assert run(tmp_path, reports) == ()
    assert (folder / RECORD_FILE).read_bytes() == record
    assert len(reports) == 1 and "Input/output error" in reports[0]
    ((_, recovered),) = run(tmp_path, reports)
    assert [s.frames for s in recovered.segments] == [100, 200, 50]


def test_failed_save_is_reported_and_retried(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path))

    def full(take_dir, record):
        raise OSError(errno.ENOSPC, "No space left on device")

    assert run(tmp_path, reports, save=full) == ()
    assert load_take(folder).status == "recording"
    assert "No space left" in reports[0]
    assert len(run(tmp_path, reports)) == 1


def test_problems_are_logged_when_no_report_is_given(tmp_path, caplog):
    folder = create_take_dir(make_tape(tmp_path), 1)
    (folder / RECORD_FILE).write_text("{half")
    assert reconcile(tmp_path) == ()
    assert RECORD_FILE in caplog.text


def test_foreign_folders_are_never_touched(tmp_path, reports):
    foreign = tmp_path / "002"
    dead_take(make_tape(tmp_path, "002"))
    (foreign / "state").unlink()
    dead_take(make_tape(tmp_path, "003-old"))
    before = snapshot(tmp_path)
    assert run(tmp_path, reports) == ()
    assert snapshot(tmp_path) == before


def test_tape_leading_into_a_checkout_is_reported(tmp_path, reports):
    checkout = tmp_path / "checkout"
    dead_take(make_tape(checkout, "002"))
    (checkout / ".git").mkdir()
    (checkout / "pyproject.toml").write_text('[project]\nname = "spool"\n')
    library = tmp_path / "library"
    library.mkdir()
    (library / "002").symlink_to(checkout / "002")
    before = snapshot(checkout)
    assert run(library, reports) == ()
    assert snapshot(checkout) == before
    assert "checkout" in reports[0]


def test_unlistable_takes_are_reported(tmp_path, monkeypatch, reports):
    dead_take(make_tape(tmp_path))

    def denied(tape):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(reconcile_module, "take_dirs", denied)
    assert run(tmp_path, reports) == ()
    assert "Permission denied" in reports[0]


def test_missing_library_has_nothing_to_recover(tmp_path, reports):
    assert run(tmp_path / "none", reports) == ()
    assert not (tmp_path / "none").exists()


def reserve_of(folder):
    """A disk reserve as a recorder that was killed leaves it behind."""
    path = folder / RESERVE_FILE
    path.write_bytes(bytes(4096))
    return path


def test_reserve_of_a_dead_take_is_removed(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path))
    reserve = reserve_of(folder)
    assert len(run(tmp_path, reports)) == 1
    assert not reserve.exists() and reports == []


@pytest.mark.parametrize("record", ["complete", "missing", "damaged"])
def test_reserve_of_any_take_that_is_not_live_is_removed(tmp_path, reports, record):
    folder = create_take_dir(make_tape(tmp_path), 1)
    if record == "complete":
        save_take(folder, TakeRecord(1, "recorded", "complete", "owner"))
    elif record == "damaged":
        (folder / RECORD_FILE).write_text("{")
    (folder / "kept.txt").write_text("the owner's")
    before = snapshot(tmp_path)
    reserve = reserve_of(folder)

    run(tmp_path, reports)

    assert not reserve.exists()
    assert snapshot(tmp_path) == before


def test_reserve_of_the_live_take_is_kept(tmp_path, reports):
    tape = make_tape(tmp_path)
    live, dead = dead_take(tape, 2), dead_take(tape, 1)
    kept, removed = reserve_of(live), reserve_of(dead)
    with RecordingLock.acquire(tmp_path) as lock:
        lock.describe("002", 2)
        run(tmp_path, reports)
    assert kept.exists() and not removed.exists()


@pytest.mark.parametrize(
    "target", ["outside the library", "the tape folder", "deeper in takes"]
)
def test_a_reserve_is_not_removed_through_a_take_link_leading_elsewhere(
    tmp_path, reports, target
):
    library = tmp_path / "library"
    tape = make_tape(library)
    elsewhere = {
        "outside the library": tmp_path / "unrelated",
        "the tape folder": tape,
        "deeper in takes": tape / "takes" / "kept" / "inner",
    }[target]
    elsewhere.mkdir(parents=True, exist_ok=True)
    theirs = reserve_of(elsewhere)
    (tape / "takes" / "01").symlink_to(elsewhere)

    run(library, reports)

    assert theirs.read_bytes() == bytes(4096)
    assert reports == []


def tape_kept_elsewhere(library, store):
    folder = dead_take(make_tape(store))
    library.mkdir()
    (library / "002").symlink_to(store / "002")
    return folder


def takes_folder_kept_elsewhere(library, store):
    tape = make_tape(library)
    (tape / "takes").rmdir()
    store.mkdir()
    (tape / "takes").symlink_to(store)
    return dead_take(tape)


@pytest.mark.parametrize("layout", [tape_kept_elsewhere, takes_folder_kept_elsewhere])
def test_reserve_of_a_take_kept_elsewhere_is_removed(tmp_path, reports, layout):
    library = tmp_path / "library"
    reserve = reserve_of(layout(library, tmp_path / "store"))
    assert len(run(library, reports)) == 1
    assert not reserve.exists() and reports == []


@pytest.mark.parametrize("make_alias", ALIASES)
def test_reserve_of_a_dead_take_with_an_alias_is_removed(
    tmp_path, reports, make_alias
):
    reserve = reserve_of(dead_take(make_tape(tmp_path)))
    make_alias(tmp_path)
    run(tmp_path, reports)
    assert not reserve.exists() and reports == []


def test_a_take_this_process_holds_is_neither_recovered_nor_unreserved(
    tmp_path, reports
):
    """Even with nothing described: the lock on the folder is enough."""
    folder = dead_take(make_tape(tmp_path))
    reserve_of(folder)
    with RecordingLock.acquire(tmp_path) as lock:
        lock.hold(folder)
        before = snapshot(tmp_path)
        assert run(tmp_path, reports) == ()
        assert snapshot(tmp_path) == before
    assert reports == []
    assert len(run(tmp_path, reports)) == 1  # let go, so it is recovered


@pytest.mark.parametrize("kind", ["symlink", "folder"])
def test_a_reserve_that_is_not_a_plain_file_is_left(tmp_path, reports, kind):
    folder = dead_take(make_tape(tmp_path))
    reserve = folder / RESERVE_FILE
    if kind == "symlink":
        (tmp_path / "mine").write_text("mine")
        reserve.symlink_to(tmp_path / "mine")
    else:
        reserve.mkdir()
    run(tmp_path, reports)
    assert os.path.lexists(reserve) and reports == []


def test_a_reserve_that_cannot_be_removed_is_reported(tmp_path, reports, monkeypatch):
    folder = dead_take(make_tape(tmp_path))
    reserve_of(folder)
    unlink = Path.unlink

    def refuse(path, *args, **kwargs):
        if path.name == RESERVE_FILE:
            raise OSError(errno.EACCES, "refused")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", refuse)
    assert len(run(tmp_path, reports)) == 1  # recovered all the same
    [report] = reports
    assert "tape 002 take 01" in report and RESERVE_FILE in report


def test_recovery_warns_of_problems_then_of_each_interrupted_take(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path))
    (folder / segment_name(1)).unlink()

    recover_and_warn(tmp_path, reports.append)
    recover_and_warn(tmp_path, reports.append)  # nothing is newly recovered

    assert reports == [
        "tape 002 take 01: seg-001.wav is missing",
        "tape 002 take 01 was interrupted; what could be recovered of it has been",
    ]
