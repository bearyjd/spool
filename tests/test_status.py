import os

import pytest
from takes import (
    NESTING_DEPTHS,
    damage,
    dead_take,
    finished_segment,
    make_tape,
    nest_calibration,
    snapshot,
)

from spool import status as status_module
from spool.cli import main
from spool.limits import RATE
from spool.lock import RecordingLock
from spool.notice import Notice
from spool.reconcile import reconcile
from spool.status import render_status
from spool.take import (
    RECORD_FILE,
    TakeRecord,
    add_notice,
    create_take_dir,
    finish,
    load_take,
    save_take,
)


def add_take(tape, number, reason="owner", frames=100, notices=()):
    folder = create_take_dir(tape, number)
    segment = finished_segment(folder, 1, frames)
    record = TakeRecord(number, "recorded", "recording", segments=(segment,))
    for notice in notices:
        record = add_notice(record, notice)
    save_take(folder, finish(record, reason))
    return folder


def step_of(text, name):
    line = next(line for line in text.splitlines() if line.startswith(f"{name} "))
    return line.removeprefix(name).strip()


def test_status_shows_interrupted_warnings_and_flags(tmp_path):
    tape = make_tape(tmp_path)
    notices = (
        Notice("clipping", 3725.0, "peaks reached full scale"),
        Notice("disconnected", 3726.0, "player disconnected"),
    )
    add_take(tape, 1, "disconnect", frames=RATE * 2, notices=notices)

    text = render_status(tmp_path)

    assert "take 01  interrupted (disconnect)  0:00:02" in text
    assert "flags: clipping, possibly truncated" in text
    assert "1:02:05  clipping: peaks reached full scale" in text
    assert "1:02:06  disconnected: player disconnected" in text


def test_status_shows_each_tapes_step(tmp_path):
    make_tape(tmp_path, "001")
    add_take(make_tape(tmp_path, "002"), 1)
    add_take(make_tape(tmp_path, "003"), 1, "stall")
    live = make_tape(tmp_path, "004")
    add_take(live, 1)
    both = make_tape(tmp_path, "005")
    add_take(both, 1)
    add_take(both, 2, "error")
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("004", 2)
        dead_take(live, 2)
        text = render_status(tmp_path)

    assert step_of(text, "001") == "no take"
    assert step_of(text, "002") == "captured"
    assert step_of(text, "003") == "interrupted"
    assert step_of(text, "004") == "recording"
    assert step_of(text, "005") == "captured"
    assert "take 02  recording" in text
    assert "take 02  interrupted (error)" in text
    assert [line[:3] for line in text.splitlines() if line[:1].isdigit()] == [
        "001", "002", "003", "004", "005",
    ]  # fmt: skip


def test_dead_take_not_yet_recovered_is_not_shown_as_recording(tmp_path):
    dead_take(make_tape(tmp_path))
    before = snapshot(tmp_path)

    text = render_status(tmp_path)

    assert step_of(text, "002") == "interrupted"
    assert "take 01  interrupted (not yet recovered)" in text
    assert snapshot(tmp_path) == before  # status only reads


def test_take_finished_while_status_looked_is_shown_finished(tmp_path, monkeypatch):
    folder = dead_take(make_tape(tmp_path))

    def finish_then_answer(root, take_dir):
        save_take(folder, finish(load_take(folder), "owner"))
        return False

    monkeypatch.setattr(status_module, "is_live", finish_then_answer)
    text = render_status(tmp_path)
    assert step_of(text, "002") == "captured"
    assert "take 01  complete (owner)" in text


def test_status_shows_the_bad_segment_of_a_recovered_take(tmp_path):
    folder = dead_take(make_tape(tmp_path))
    (folder / "seg-002.wav").write_bytes(b"")
    reconcile(tmp_path, report=lambda message: None)

    text = render_status(tmp_path)

    assert "take 01  interrupted (killed)" in text
    assert "interrupted: seg-002.wav could not be recovered" in text


def test_a_live_take_is_recording_under_every_alias(tmp_path):
    tape = make_tape(tmp_path)
    (tmp_path / "003").symlink_to("002")
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        dead_take(tape)
        (tape / "takes" / "02").symlink_to("01")
        text = render_status(tmp_path)
    assert step_of(text, "002") == step_of(text, "003") == "recording"
    assert [line.strip() for line in text.splitlines() if "take " in line] == [
        "take 01  recording",
        "take 02  recording",
    ] * 2


@pytest.mark.parametrize("depth", NESTING_DEPTHS)
def test_deeply_nested_record_never_crashes_status(tmp_path, depth):
    tape = make_tape(tmp_path)
    nest_calibration(add_take(tape, 1), depth)
    add_take(tape, 2)
    text = render_status(tmp_path)
    assert step_of(text, "002") == "captured"
    assert "take 01  " in text and "take 02  complete (owner)" in text


def test_unwritable_text_in_a_record_does_not_cost_the_table(tmp_path):
    tape = make_tape(tmp_path)
    notice = {"kind": "zeros", "at_s": 0, "message": "\udce9"}
    damage(add_take(tape, 1), notices=[notice])
    add_take(tape, 2)
    text = render_status(tmp_path)
    text.encode("utf-8")
    assert "take 01  cannot read the record" in text
    assert "take 02  complete (owner)" in text


def test_control_characters_in_a_warning_are_escaped(tmp_path):
    message = "gone\x1b[2J\r\n002  captured"
    add_take(make_tape(tmp_path), 1, notices=(Notice("zeros", 1.0, message),))
    text = render_status(tmp_path)
    assert "\x1b" not in text and "\r" not in text
    assert f"0:00:01  zeros: {message!r}" in text
    assert len(text.splitlines()) == 3  # tape, take and the one warning


def test_status_reports_take_folder_without_record(tmp_path):
    folder = create_take_dir(make_tape(tmp_path), 1)
    text = render_status(tmp_path)
    assert step_of(text, "002") == "needs attention"
    assert f"take 01  no record in {folder}" in text


def test_live_take_without_record_yet_is_recording(tmp_path):
    tape = make_tape(tmp_path)
    with RecordingLock.acquire(tmp_path) as held:
        held.describe("002", 1)
        create_take_dir(tape, 1)
        text = render_status(tmp_path)
    assert step_of(text, "002") == "recording"
    assert "no record" not in text


@pytest.mark.parametrize("content", ["{half", '{"version": 1}'])
def test_status_reports_a_corrupt_record(tmp_path, content):
    tape = make_tape(tmp_path)
    folder = add_take(tape, 1)
    (folder / RECORD_FILE).write_text(content)
    add_take(make_tape(tmp_path, "003"), 1)
    before = snapshot(tmp_path)

    text = render_status(tmp_path)

    assert step_of(text, "002") == "needs attention"
    assert "take 01  cannot read the record" in text
    assert RECORD_FILE in text
    assert step_of(text, "003") == "captured"
    assert snapshot(tmp_path) == before


def test_status_reports_a_missing_segment(tmp_path):
    folder = add_take(make_tape(tmp_path), 1)
    (folder / "seg-001.wav").unlink()
    text = render_status(tmp_path)
    assert "seg-001.wav is missing" in text


def test_status_shows_an_imported_take_with_its_flags_in_words(tmp_path):
    folder = create_take_dir(make_tape(tmp_path), 1)
    first = finished_segment(folder, 1, 10)
    record = TakeRecord(
        1, "imported", "complete", segments=(first,), flags=("calibration_override",)
    )
    save_take(folder, record)
    text = render_status(tmp_path)
    assert "take 01  complete  0:00:00" in text
    assert "flags: calibration override" in text
    assert "missing" not in text


def test_status_lists_foreign_folder_as_not_managed(tmp_path):
    (tmp_path / "002").mkdir()
    (tmp_path / "002" / "side-a.bin").write_bytes(b"mine")
    dead_take(make_tape(tmp_path, "old-tapes"))
    make_tape(tmp_path, "003")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "script.sh").write_text("echo")
    before = snapshot(tmp_path)

    text = render_status(tmp_path)

    assert step_of(text, "002") == "not managed by Spool"
    assert step_of(text, "old-tapes") == "not managed by Spool"
    assert step_of(text, "003") == "no take"
    assert "take" not in text.split("old-tapes")[1]
    assert "hidden" not in text and "script.sh" not in text
    assert snapshot(tmp_path) == before


def test_odd_folder_names_cannot_break_the_output(tmp_path):
    (tmp_path / "bad\x1b[2J").mkdir()
    (tmp_path / "latin-\udce9").mkdir()
    text = render_status(tmp_path)
    assert "\x1b" not in text
    text.encode("utf-8")


def test_tape_leading_into_a_checkout_is_reported(tmp_path):
    checkout = tmp_path / "checkout"
    make_tape(checkout, "002")
    (checkout / ".git").mkdir()
    (checkout / "pyproject.toml").write_text('[project]\nname = "spool"\n')
    library = tmp_path / "library"
    library.mkdir()
    (library / "002").symlink_to(checkout / "002")
    add_take(make_tape(library, "003"), 1)
    text = render_status(library)
    assert "002" in text and "checkout" in text
    assert step_of(text, "003") == "captured"


def test_unlistable_takes_are_reported(tmp_path, monkeypatch):
    make_tape(tmp_path)

    def denied(tape):
        raise PermissionError("Permission denied")

    monkeypatch.setattr(status_module, "take_dirs", denied)
    text = render_status(tmp_path)
    assert "002" in text and "Permission denied" in text


@pytest.mark.parametrize("name", ["empty", "missing"])
def test_library_without_tapes(tmp_path, name):
    root = tmp_path / name
    if name == "empty":
        root.mkdir()
    assert render_status(root) == f"No tapes in {root}"
    assert root.exists() == (name == "empty")


def test_status_reports_leftover_partial_imports_and_keeps_them(tmp_path):
    tape = make_tape(tmp_path)
    add_take(tape, 1)
    left = tape / "takes" / ".partial-0a1b"
    left.mkdir()
    (left / "seg-001.wav").write_bytes(b"half")
    odd = tape / "takes" / ".partial-\x1b[2J"
    odd.mkdir()
    (tape / "takes" / ".other").mkdir()
    only = make_tape(tmp_path, "003")
    (only / "takes" / ".partial-ffff").mkdir()
    before = snapshot(tmp_path)

    reconcile(tmp_path)
    text = render_status(tmp_path)

    assert f"unfinished import in {left}" in text
    assert "left as it is" in text
    assert text.count("safe to delete once no import is running") == 3
    assert "\x1b" not in text
    assert ".other" not in text
    assert step_of(text, "002") == "captured"
    assert step_of(text, "003") == "no take"
    assert text.count("unfinished import") == 3
    assert snapshot(tmp_path) == before


def test_status_with_a_fifo_for_a_lock_file_reports_and_recovers_nothing(
    tmp_path, monkeypatch, capsys, deadline
):
    library = tmp_path / "tapes"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no real configuration
    monkeypatch.setenv("SPOOL_LIBRARY", str(library))
    folder = dead_take(make_tape(library))
    os.mkfifo(library / ".record.lock")
    before = snapshot(folder)

    assert main(["status"]) == 0

    said = "".join(capsys.readouterr())
    assert "tape 002 take 01 was not recovered" in said
    assert ".record.lock is not used: it is not a regular file" in said
    assert snapshot(folder) == before  # whether it is live cannot be judged


def test_status_with_a_fifo_for_a_record_reports_it_and_goes_on(
    tmp_path, monkeypatch, capsys, deadline
):
    library = tmp_path / "tapes"
    monkeypatch.setenv("SPOOL_LIBRARY", str(library))
    tape = make_tape(library)
    os.mkfifo(create_take_dir(tape, 1) / RECORD_FILE)
    add_take(tape, 2)

    assert main(["status"]) == 0

    said = "".join(capsys.readouterr())
    assert "tape 002 take 01 was not recovered" in said
    assert "take 01  cannot read the record" in said
    assert "take.json is not a regular file" in said
    assert "take 02  complete" in said
