import json

import pytest
from takes import NESTING_DEPTHS, make_tape, nest_calibration, snapshot

from spool import take as take_module
from spool.library import LibraryError
from spool.notice import KINDS, Notice
from spool.take import (
    RECORD_FILE,
    Segment,
    TakeRecord,
    add_notice,
    create_take_dir,
    finish,
    load_take,
    next_take_number,
    save_take,
    segment_name,
    take_dirs,
)

TRUNCATING = ("cap", "disconnect", "stall", "moved", "disk_full", "killed")
FULL = TakeRecord(
    number=3,
    source="imported",
    status="interrupted",
    stop_reason="stall",
    segments=(Segment("seg-001.wav", 10, 0.0), Segment("seg-002.wav", 0, None),
              Segment("seg-003.wav", 5, 0.6)),
    gain_db=-12.5,
    calibration={"peak_db": -7.5, "passed": False},
    notices=(Notice("no_frames", 2.0, "no frames"),),
    flags=("possibly_truncated", "gap"),
    source_sha256=("ab" * 32,),
)  # fmt: skip


def record(**changes):
    return TakeRecord(
        **{"number": 1, "source": "recorded", "status": "recording"} | changes
    )


@pytest.mark.parametrize("reason", ["owner", "cap"])
def test_finish_completes(reason):
    done = finish(record(), reason)
    assert (done.status, done.stop_reason) == ("complete", reason)


@pytest.mark.parametrize(
    "reason",
    ["startup_timeout", "disconnect", "stall", "moved", "disk_full", "terminated",
     "error", "killed"],
)  # fmt: skip
def test_finish_interrupts(reason):
    done = finish(record(), reason)
    assert (done.status, done.stop_reason) == ("interrupted", reason)


@pytest.mark.parametrize(
    "reason",
    ["owner", "cap", "startup_timeout", "disconnect", "stall", "moved", "disk_full",
     "terminated", "error", "killed"],
)  # fmt: skip
def test_finish_flags_possibly_truncated(reason):
    flags = finish(record(), reason).flags
    assert flags == (("possibly_truncated",) if reason in TRUNCATING else ())


@pytest.mark.parametrize(
    "reason", ["startup_timeout", "terminated", "error", "disk_full"]
)
def test_finish_flags_an_interrupted_take_with_a_disk_full_notice(reason):
    full = record(notices=(Notice("disk_full", 1.0, "full"),))
    assert finish(full, reason).flags == ("possibly_truncated",)


@pytest.mark.parametrize("reason", ["owner", "terminated", "error"])
def test_a_disk_full_notice_on_an_interrupted_take_flags_it_once(reason):
    before = record(status="interrupted", stop_reason=reason)
    after = before
    for at_s in (1.0, 2.0):
        after = add_notice(after, Notice("disk_full", at_s, "full"))
    assert after.flags == ("possibly_truncated",)
    assert before == record(status="interrupted", stop_reason=reason)


@pytest.mark.parametrize("status", ["recording", "complete"])
def test_a_disk_full_notice_flags_only_interrupted_takes(status):
    noted = add_notice(record(status=status), Notice("disk_full", 1.0, "full"))
    assert noted.flags == ()


def test_a_low_disk_warning_does_not_flag_truncation():
    low = Notice("disk_low", 1.0, "low")
    assert finish(record(notices=(low,)), "error").flags == ()
    interrupted = record(status="interrupted", stop_reason="error")
    assert add_notice(interrupted, low).flags == ()


def test_finish_returns_a_new_record_and_refuses_unknown_reasons():
    before = record()
    finish(before, "cap")
    assert before == record()
    with pytest.raises(ValueError, match="bored"):
        finish(before, "bored")


@pytest.mark.parametrize("kind", KINDS)
def test_add_notice_adds_the_matching_flag(kind):
    flags = {
        "clipping": ("clipping",),
        "channel_lost": ("channel_lost",),
        "overrun": ("overrun",),
        "gain_changed": ("gain_changed",),
        "resumed": ("gap",),
        "dropout": ("possible_dropout",),
    }
    notice = Notice(kind, 1.0, "message")
    before = record()
    after = add_notice(before, notice)
    assert after.notices == (notice,)
    assert after.flags == flags.get(kind, ())
    assert before == record()


def test_repeated_notices_are_all_kept_with_one_flag():
    after = record(flags=("calibration_override",))
    for at_s in (1.0, 2.0):
        after = add_notice(after, Notice("clipping", at_s, "again"))
    assert [n.at_s for n in after.notices] == [1.0, 2.0]
    assert after.flags == ("calibration_override", "clipping")


def test_segment_names():
    assert segment_name(1) == "seg-001.wav"
    assert segment_name(1000) == "seg-1000.wav"


@pytest.mark.parametrize("saved", [record(), FULL])
def test_saved_record_loads_equal(tmp_path, saved):
    save_take(tmp_path, saved)
    assert load_take(tmp_path) == saved
    assert json.loads((tmp_path / RECORD_FILE).read_text())["version"] == 1
    assert [p.name for p in tmp_path.iterdir()] == [RECORD_FILE]


def broken(**changes):
    def edit(data):
        return json.dumps(data | changes)

    return edit


SEGMENT = {"file": "seg-001.wav", "frames": 1, "gap_before_s": 0.0}


@pytest.mark.parametrize(
    "edit",
    [
        lambda data: "{",
        lambda data: "[]",
        lambda data: json.dumps({k: v for k, v in data.items() if k != "status"}),
        broken(version=2),
        broken(surprise=1),
        broken(number="1"),
        broken(number=0),
        broken(source="stolen"),
        broken(status="done"),
        broken(stop_reason="bored"),
        broken(stop_reason=["owner"]),
        broken(segments=3),
        broken(segments=[3]),
        broken(segments=[SEGMENT | {"file": "../../01/seg-001.wav"}]),
        broken(segments=[SEGMENT | {"file": 1}]),
        broken(segments=[SEGMENT | {"frames": -1}]),
        broken(segments=[SEGMENT | {"frames": 1.5}]),
        broken(segments=[SEGMENT | {"gap_before_s": "long"}]),
        broken(gain_db="loud"),
        broken(calibration=[1]),
        broken(notices=[{"kind": "loud", "at_s": 0, "message": ""}]),
        broken(notices=[{"kind": "zeros", "at_s": "0", "message": ""}]),
        broken(notices=[{"kind": "zeros", "at_s": 0, "message": None}]),
        broken(notices=[{"kind": "zeros"}]),
        broken(flags=["shiny"]),
        broken(flags="gap"),
        broken(source_sha256=[1]),
        # Lone surrogates: readable as JSON escapes, but not writable as text.
        broken(notices=[{"kind": "zeros", "at_s": 0, "message": "a \udce9"}]),
        broken(source_sha256=["\udce9"]),
        broken(calibration={"note": "\udce9"}),
        broken(calibration={"\udce9": 1}),
        broken(**{"\udce9": 1}),
    ],
)  # fmt: skip
def test_bad_record_is_a_value_error_naming_the_file(tmp_path, edit):
    save_take(tmp_path, record())
    path = tmp_path / RECORD_FILE
    path.write_text(edit(json.loads(path.read_text())))
    with pytest.raises(ValueError, match=RECORD_FILE):
        load_take(tmp_path)


@pytest.mark.parametrize("depth", NESTING_DEPTHS)
def test_record_loads_only_if_it_can_be_saved_again(tmp_path, depth):
    save_take(tmp_path, record())
    nest_calibration(tmp_path, depth)
    try:
        loaded = load_take(tmp_path)
    except ValueError as error:
        assert RECORD_FILE in str(error)
    else:
        save_take(tmp_path, loaded)


def test_deeply_nested_record_is_a_value_error(tmp_path):
    save_take(tmp_path, record())
    nest_calibration(tmp_path, 3000)
    with pytest.raises(ValueError, match=RECORD_FILE):
        load_take(tmp_path)


def test_missing_record_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_take(tmp_path)


def test_takes_are_numbered_after_the_largest(tmp_path):
    tape = make_tape(tmp_path)
    assert next_take_number(tape) == 1
    for name in ("01", "07", ".partial-ab", "old", "3-old"):
        (tape / "takes" / name).mkdir()
    (tape / "takes" / "12").write_text("a file is not a take")
    assert next_take_number(tape) == 13  # but it holds its number
    assert take_dirs(tape) == (
        (1, tape / "takes" / "01"),
        (7, tape / "takes" / "07"),
    )


@pytest.mark.parametrize("kind", ["file", "dangling link"])
def test_a_number_held_by_something_else_is_not_given_out(tmp_path, kind):
    tape = make_tape(tmp_path)
    held = tape / "takes" / "01"
    if kind == "file":
        held.write_text("mine")
    else:
        held.symlink_to("nowhere")
    assert next_take_number(tape) == 2
    assert take_dirs(tape) == ()
    assert create_take_dir(tape, next_take_number(tape)).name == "02"


def test_takes_are_listed_in_number_order(tmp_path):
    tape = make_tape(tmp_path)
    for name in ("100", "99"):
        (tape / "takes" / name).mkdir()
    assert [number for number, _ in take_dirs(tape)] == [99, 100]


def test_tape_without_takes_folder_starts_at_one(tmp_path):
    assert next_take_number(tmp_path) == 1
    assert take_dirs(tmp_path) == ()
    assert create_take_dir(tmp_path, 1) == tmp_path / "takes" / "01"


def test_create_take_dir_never_reuses_a_folder(tmp_path):
    tape = make_tape(tmp_path)
    folder = create_take_dir(tape, 1)
    assert folder == tape / "takes" / "01"
    (folder / "seg-001.wav").write_bytes(b"audio")
    before = snapshot(tape)
    with pytest.raises(FileExistsError):
        create_take_dir(tape, 1)
    assert snapshot(tape) == before


def test_new_take_folder_is_made_durable(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(take_module, "fsync_dir", synced.append)
    tape = make_tape(tmp_path)
    create_take_dir(tape, 1)
    assert synced == [tape / "takes"]


def test_new_takes_folder_is_made_durable(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(take_module, "fsync_dir", synced.append)
    create_take_dir(tmp_path, 1)
    assert synced == [tmp_path, tmp_path / "takes"]


def test_take_folder_inside_a_checkout_is_refused(tmp_path):
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    (checkout / "pyproject.toml").write_text('[project]\nname = "spool"\n')
    tape = tmp_path / "002"
    tape.mkdir()
    (tape / "takes").symlink_to(checkout)
    with pytest.raises(LibraryError):
        create_take_dir(tape, 1)
    assert not (checkout / "01").exists()
