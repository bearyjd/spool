import errno
from dataclasses import replace

import pytest
from takes import (
    HEADER_BYTES,
    dead_take,
    finished_segment,
    make_tape,
    pcm,
    snapshot,
    unfinished_segment,
)

from spool import reconcile as reconcile_module
from spool.lock import RecordingLock
from spool.notice import Notice
from spool.reconcile import reconcile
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

    def finish_then_answer(root):
        record = replace(load_take(folder), status="complete", stop_reason="owner")
        save_take(folder, record)
        saved.update(snapshot(tmp_path))
        # the recorder has already released the lock

    monkeypatch.setattr(reconcile_module, "active_take", finish_then_answer)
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


def test_missing_segment_is_reported_and_nothing_is_touched(tmp_path, reports):
    folder = dead_take(make_tape(tmp_path))
    listed = (Segment(segment_name(1), 0, 0.0), Segment(segment_name(2), 0, None))
    save_take(folder, replace(load_take(folder), segments=listed))
    before = snapshot(tmp_path)

    assert run(tmp_path, reports) == ()

    assert snapshot(tmp_path) == before
    assert len(reports) == 1 and "seg-002.wav" in reports[0]


def test_symlinked_segment_is_never_followed(tmp_path, reports):
    tape = make_tape(tmp_path)
    elsewhere = unfinished_segment(tmp_path, 1, 100)
    folder = create_take_dir(tape, 1)
    save_take(folder, TakeRecord(1, "recorded", "recording"))
    (folder / "seg-001.wav").symlink_to(elsewhere)
    before = elsewhere.read_bytes()
    assert run(tmp_path, reports) == ()
    assert elsewhere.read_bytes() == before
    assert "seg-001.wav" in reports[0]


def test_rejected_segment_keeps_the_take_unrecovered(tmp_path, reports):
    tape = make_tape(tmp_path)
    bad = dead_take(tape, 1, frames=100)
    (bad / "seg-002.wav").write_bytes(b"")  # created, header never reached disk
    dead_take(tape, 2)
    before = snapshot(bad)

    recovered = run(tmp_path, reports)

    assert [r.number for _, r in recovered] == [2]
    assert snapshot(bad) == before  # not even the good segment before it
    assert len(reports) == 1 and "seg-002.wav" in reports[0]


def test_failed_recovery_is_reported_and_retried(tmp_path, monkeypatch, reports):
    folder = dead_take(make_tape(tmp_path))

    def failing(path):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_module, "recover_wav", failing)
        assert run(tmp_path, reports) == ()
    assert load_take(folder).status == "recording"
    assert "Input/output error" in reports[0]
    assert len(run(tmp_path, reports)) == 1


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
