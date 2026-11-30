import io
import math
import os
import re
import stat
import struct
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from takes import make_tape, pcm, snapshot, unfinished_segment

from spool import importer
from spool.cli import main
from spool.importer import ImportRefused, import_take
from spool.limits import Limits
from spool.lock import Busy, RecordingLock
from spool.take import load_take, save_take

FRAMES = 4800  # a tenth of a second


@pytest.fixture(autouse=True)
def free_space(monkeypatch):
    """Plenty of room, whatever the machine running the tests has left."""
    space = SimpleNamespace(free=2**50)
    monkeypatch.setattr(importer.shutil, "disk_usage", lambda path: space)
    return space


@pytest.fixture
def tape(tmp_path):
    return make_tape(tmp_path / "tapes", "001")


@pytest.fixture
def sources(tmp_path):
    folder = tmp_path / "originals"
    folder.mkdir()
    return folder


@pytest.fixture
def library(tmp_path, monkeypatch):
    """The command's library; HOME is moved so no real configuration is read."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SPOOL_LIBRARY", str(tmp_path / "tapes"))
    return tmp_path / "tapes"


def wav_bytes(frames=FRAMES, rate=48_000, channels=2, width=2, seed=0):
    size = frames * channels * width
    audio = bytes((index + seed) % 251 for index in range(size))
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(audio)
    return out.getvalue()


def make_wav(folder, name="a.wav", **layout):
    path = folder / name
    path.write_bytes(wav_bytes(**layout))
    return path


def two_files(sources):
    return [make_wav(sources, "a.wav"), make_wav(sources, "b.wav", seed=7)]


def with_list_chunk(content):
    """The WAV with a LIST chunk between "fmt " and "data"."""
    extra = struct.pack("<4sI4s", b"LIST", 4, b"INFO")
    body = content[8:36] + extra + content[36:]
    return b"RIFF" + struct.pack("<I", len(body)) + body


def flawed(folder, flaw):
    path = folder / f"{flaw}.wav"
    content = {
        "44100": wav_bytes(rate=44_100),
        "mono": wav_bytes(channels=1),
        "24bit": wav_bytes(width=3),
        "truncated": wav_bytes()[:-400],
        "not_wav": b"this is not audio " * 10,
        "empty": b"",
        "no_frames": wav_bytes(frames=0),
    }[flaw]
    path.write_bytes(content)
    return path


def entries(tape):
    return sorted(entry.name for entry in (tape / "takes").iterdir())


def failing_fsync(call, error):
    """An fsync that raises ``error`` on its ``call``-th use."""
    calls = []

    def fsync(descriptor):
        calls.append(descriptor)
        if len(calls) == call:
            raise error
        os.fsync(descriptor)

    return fsync


def once(action):
    """An fsync that does ``action`` the first time it is used."""
    done = []

    def fsync(descriptor):
        if not done:
            done.append(True)
            action()
        os.fsync(descriptor)

    return fsync


def listing(root):
    """Every entry with its type and bytes, never opening a pipe or following links."""

    def content(path):
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            return mode, os.readlink(path)
        return mode, path.read_bytes() if stat.S_ISREG(mode) else None

    return {path: content(path) for path in sorted(root.rglob("*"))}


def gap_options(gaps):
    return [word for gap in gaps for word in ("--gap", gap)]


def test_two_files_become_two_segments_with_gap(tape, sources):
    files = two_files(sources)

    record, added = import_take(tape, files, (0.6,))

    folder = tape / "takes" / "01"
    assert added is True
    assert load_take(folder) == record
    assert (record.number, record.source, record.status) == (1, "imported", "complete")
    assert record.stop_reason is None
    assert [segment.file for segment in record.segments] == [
        "seg-001.wav",
        "seg-002.wav",
    ]
    assert [segment.frames for segment in record.segments] == [FRAMES, FRAMES]
    assert [segment.gap_before_s for segment in record.segments] == [0.0, 0.6]
    assert record.flags == ("gap",)
    for segment, source in zip(record.segments, files, strict=True):
        assert (folder / segment.file).read_bytes() == source.read_bytes()
    assert sorted(p.name for p in folder.iterdir()) == [
        "seg-001.wav",
        "seg-002.wav",
        "take.json",
    ]
    assert entries(tape) == ["01"]


def test_a_gap_of_zero_is_not_flagged(tape, sources):
    record, _ = import_take(tape, two_files(sources), (0.0,))

    assert [segment.gap_before_s for segment in record.segments] == [0.0, 0.0]
    assert record.flags == ()


def test_one_file_has_no_gap(tape, sources):
    record, _ = import_take(tape, [make_wav(sources)], ())

    assert [segment.gap_before_s for segment in record.segments] == [0.0]
    assert record.flags == ()


@pytest.mark.parametrize("gaps", [(), (None,)])
def test_gap_defaults_to_unknown(tape, sources, gaps):
    record, _ = import_take(tape, two_files(sources), gaps)

    assert [segment.gap_before_s for segment in record.segments] == [0.0, None]
    assert record.flags == ("gap",)


@pytest.mark.parametrize("gaps", [(0.0, 0.0), (0.0, 0.0, 0.0)])
def test_wrong_gap_count_is_refused(tape, sources, gaps):
    with pytest.raises(ImportRefused, match="gap"):
        import_take(tape, two_files(sources), gaps)

    assert entries(tape) == []


@pytest.mark.parametrize("gap", [-0.5, math.nan, math.inf])
def test_impossible_gap_is_refused(tape, sources, gap):
    with pytest.raises(ImportRefused, match="gap"):
        import_take(tape, two_files(sources), (gap,))

    assert entries(tape) == []


def test_no_files_is_refused(tape):
    with pytest.raises(ImportRefused, match="no files"):
        import_take(tape, [], ())

    assert entries(tape) == []


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize(
    "flaw",
    ["44100", "mono", "24bit", "truncated", "not_wav", "empty", "no_frames"],
)
def test_bad_file_creates_no_take(tape, sources, flaw, position):
    files = [make_wav(sources)]
    files.insert(position, flawed(sources, flaw))
    before = snapshot(tape)

    with pytest.raises(ImportRefused, match=f"{flaw}.wav"):
        import_take(tape, files, ())

    assert snapshot(tape) == before


def test_stale_header_is_refused(tape, sources):
    stale = unfinished_segment(sources, 1, FRAMES)

    with pytest.raises(ImportRefused, match="seg-001.wav.*header"):
        import_take(tape, [stale], ())

    assert entries(tape) == []
    assert stale.read_bytes().endswith(pcm(FRAMES))


# A final tag and short zero padding are healthy: no reader takes them for audio.
@pytest.mark.parametrize(
    "tail", [b"TAG" + bytes(125), bytes(100)], ids=["tag", "padding"]
)
def test_a_tag_or_short_padding_after_the_audio_is_imported(tape, sources, tail):
    source = sources / "tailed.wav"
    source.write_bytes(wav_bytes() + tail)

    record, added = import_take(tape, [source], ())

    copy = tape / "takes" / f"{record.number:02d}" / "seg-001.wav"
    assert added
    assert copy.read_bytes() == source.read_bytes() == wav_bytes() + tail


# Anything else after the claimed audio may be audio that readers cannot see.
@pytest.mark.parametrize(
    "tail", [bytes(range(1, 101)), bytes(5000)], ids=["junk", "long-zeros"]
)
def test_trailing_bytes_are_refused_with_an_accurate_message(tape, sources, tail):
    source = sources / "tailed.wav"
    source.write_bytes(wav_bytes() + tail)

    with pytest.raises(ImportRefused) as refused:
        import_take(tape, [source], ())

    message = str(refused.value)
    declared, held = re.findall(r"([0-9]+\.[0-9]+) s\b", message)
    assert float(declared) == 0.1
    assert float(held) > float(declared)
    for words in ("tailed.wav", "header", "never finished", "long run of zeros"):
        assert words in message
    assert "tag or padding" not in message
    assert "file was not changed" in message
    assert source.read_bytes() == wav_bytes() + tail
    assert entries(tape) == []


@pytest.mark.parametrize("kind", ["missing", "folder", "fifo"])
def test_what_is_not_a_file_is_refused(tape, sources, kind):
    path = sources / f"{kind}.wav"
    if kind == "folder":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)

    with pytest.raises(ImportRefused, match=f"{kind}.wav"):
        import_take(tape, [path], ())

    assert entries(tape) == []


def test_wav_with_extra_chunk_is_accepted(tape, sources):
    source = sources / "listed.wav"
    source.write_bytes(with_list_chunk(wav_bytes()))

    record, _ = import_take(tape, [source], ())

    assert record.segments[0].frames == FRAMES
    assert (tape / "takes/01/seg-001.wav").read_bytes() == source.read_bytes()


def test_originals_unchanged(tape, sources):
    files = two_files(sources)
    for source in files:
        os.utime(source, ns=(1_000_000_000, 2_000_000_000))
    before = [(f.read_bytes(), f.stat().st_mtime_ns, f.stat().st_mode) for f in files]

    import_take(tape, files, ())

    after = [(f.read_bytes(), f.stat().st_mtime_ns, f.stat().st_mode) for f in files]
    assert after == before
    assert sorted(p.name for p in sources.iterdir()) == ["a.wav", "b.wav"]


def test_same_files_again_is_a_noop(tape, sources, free_space):
    files = two_files(sources)
    first, _ = import_take(tape, files, (0.6,))
    before = snapshot(tape)
    free_space.free = 0  # nothing is copied, so no room is needed

    again, added = import_take(tape, files, (0.6,))

    assert (again, added) == (first, False)
    assert snapshot(tape) == before


def test_the_same_audio_under_other_names_is_a_noop(tape, sources):
    original = make_wav(sources)
    first, _ = import_take(tape, [original], ())
    renamed = original.rename(sources / "renamed.wav")

    assert import_take(tape, [renamed], ()) == (first, False)


def test_other_files_or_order_become_a_new_take(tape, sources):
    a, b = two_files(sources)
    import_take(tape, [a, b], ())

    swapped, added = import_take(tape, [b, a], ())
    alone, added_alone = import_take(tape, [a], ())

    assert (swapped.number, added) == (2, True)
    assert (alone.number, added_alone) == (3, True)


def altered(path):
    content = path.read_bytes()
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))


def shortened(path):
    path.write_bytes(path.read_bytes()[:-4])


def replaced_by_a_folder(path):
    path.unlink()
    path.mkdir()


def replaced_by_a_fifo(path):
    path.unlink()
    os.mkfifo(path)


def linked_to_the_original(path):
    # The same bytes, but deleting the original would lose them.
    original = path.parents[4] / "originals" / "b.wav"
    path.unlink()
    path.symlink_to(original)


@pytest.mark.parametrize(
    "harm, reason",
    [
        (Path.unlink, "missing"),
        (altered, "changed"),
        (shortened, "changed"),
        (replaced_by_a_folder, "not a regular file"),
        (replaced_by_a_fifo, "not a regular file"),
        (linked_to_the_original, "not a regular file"),
    ],
)
def test_a_damaged_take_is_not_called_already_imported(tape, sources, harm, reason):
    files = two_files(sources)
    import_take(tape, files, ())
    harm(tape / "takes" / "01" / "seg-002.wav")
    before = listing(tape.parent.parent)
    synced = []

    with pytest.raises(ImportRefused) as refused:
        import_take(tape, files, (), fsync=synced.append)

    message = str(refused.value)
    assert f"seg-002.wav is {reason}" in message
    assert "seg-001.wav" not in message
    assert "keep the originals" in message
    assert synced == []
    assert listing(tape.parent.parent) == before


def test_every_damaged_segment_is_named(tape, sources):
    files = two_files(sources)
    import_take(tape, files, ())
    (tape / "takes/01/seg-001.wav").unlink()
    altered(tape / "takes/01/seg-002.wav")

    with pytest.raises(ImportRefused, match="seg-001.wav.*seg-002.wav"):
        import_take(tape, files, ())


def test_an_unreadable_segment_is_named(tape, sources, monkeypatch):
    files = two_files(sources)
    import_take(tape, files, ())
    real = importer._sha256

    def sha256(path):
        if path.name == "seg-002.wav":
            raise OSError(5, "input/output error")
        return real(path)

    monkeypatch.setattr(importer, "_sha256", sha256)

    with pytest.raises(ImportRefused, match="seg-002.wav cannot be read"):
        import_take(tape, files, ())


@pytest.mark.parametrize("kept", [0, 1])
def test_a_record_that_lost_segments_is_not_called_already_imported(
    tape, sources, kept
):
    files = two_files(sources)
    record, _ = import_take(tape, files, ())
    folder = tape / "takes" / "01"
    save_take(folder, replace(record, segments=record.segments[:kept]))
    before = snapshot(tape)

    with pytest.raises(ImportRefused, match=f"lists {kept} segment.*2 files"):
        import_take(tape, files, ())

    assert snapshot(tape) == before


@pytest.mark.parametrize("damage", [b"not json", None])
def test_a_take_without_a_readable_record_does_not_stop_an_import(
    tape, sources, damage
):
    broken = tape / "takes" / "01"
    broken.mkdir()
    if damage is not None:
        (broken / "take.json").write_bytes(damage)
    before = snapshot(broken)

    record, added = import_take(tape, [make_wav(sources)], ())

    assert (record.number, added) == (2, True)
    assert snapshot(broken) == before


@pytest.mark.parametrize("error", [OSError(28, "no space"), KeyboardInterrupt()])
@pytest.mark.parametrize("call", [1, 2, 3])
def test_interrupted_copy_leaves_no_take_and_retry_works(tape, sources, call, error):
    files = two_files(sources)
    expected = ImportRefused if isinstance(error, OSError) else KeyboardInterrupt

    with pytest.raises(expected):
        import_take(tape, files, (), fsync=failing_fsync(call, error))

    (left,) = entries(tape)
    assert left.startswith(".partial-")
    kept = snapshot(tape / "takes" / left)

    record, added = import_take(tape, files, ())

    assert (record.number, added) == (1, True)
    assert entries(tape) == [left, "01"]
    assert snapshot(tape / "takes" / left) == kept


def test_a_failed_copy_names_the_folder_left_behind(tape, sources):
    fsync = failing_fsync(1, OSError(5, "input/output error"))

    with pytest.raises(ImportRefused, match=r"\.partial-") as refused:
        import_take(tape, [make_wav(sources)], (), fsync=fsync)

    assert "safe to delete once no import is running" in str(refused.value)
    assert len(entries(tape)) == 1  # and it was not deleted here


def test_failure_after_the_rename_keeps_the_take(tape, sources):
    # One sync for the file, one for its folder, then the one after the rename.
    fsync = failing_fsync(3, OSError(5, "input/output error"))
    files = [make_wav(sources)]

    with pytest.raises(OSError, match="input/output"):
        import_take(tape, files, (), fsync=fsync)

    assert entries(tape) == ["01"]
    synced = []
    record, added = import_take(tape, files, (), fsync=synced.append)
    assert (record.number, added) == (1, False)
    assert synced  # the rename is made durable by the second attempt


def test_a_copy_that_differs_is_refused(tape, sources):
    a, b = two_files(sources)

    # The second original changes after it was checked, before it is copied.
    fsync = once(lambda: b.write_bytes(wav_bytes(seed=99)))
    with pytest.raises(ImportRefused, match="b.wav"):
        import_take(tape, [a, b], (), fsync=fsync)

    (left,) = entries(tape)
    assert left.startswith(".partial-")


def test_everything_is_synced_before_the_take_appears(tape, sources):
    seen = []

    def fsync(descriptor):
        path = os.readlink(f"/proc/self/fd/{descriptor}")
        seen.append((os.path.basename(path), (tape / "takes/01").exists()))

    import_take(tape, two_files(sources), (), fsync=fsync)

    names = [name for name, _ in seen]
    assert names[:2] == ["seg-001.wav", "seg-002.wav"]
    assert names[2].startswith(".partial-")
    assert seen[3] == ("takes", True)
    assert [exists for _, exists in seen[:3]] == [False, False, False]


@pytest.mark.parametrize("kind", ["file", "dangling link"])
def test_what_takes_the_next_take_name_meanwhile_is_not_replaced(tape, sources, kind):
    target = tape / "takes" / "01"

    def make():
        if kind == "file":
            target.write_bytes(b"mine")
        else:
            target.symlink_to(tape / "nowhere")

    with pytest.raises(ImportRefused, match="already exists"):
        import_take(tape, [make_wav(sources)], (), fsync=once(make))

    assert target.is_symlink() or target.read_bytes() == b"mine"


def test_an_empty_folder_appearing_meanwhile_is_not_replaced(tape, sources):
    # Renaming a folder onto an empty one would silently replace it.
    target = tape / "takes" / "01"
    made = []

    def make():
        target.mkdir()
        made.append(target.stat().st_ino)

    with pytest.raises(ImportRefused, match="already exists"):
        import_take(tape, [make_wav(sources)], (), fsync=once(make))

    assert target.stat().st_ino == made[0]
    assert list(target.iterdir()) == []


def test_a_missing_takes_folder_is_made(tape, sources):
    (tape / "takes").rmdir()

    record, _ = import_take(tape, [make_wav(sources)], ())

    assert record.number == 1
    assert entries(tape) == ["01"]


@pytest.mark.parametrize("number", ["009", "not-a-tape"])
def test_unknown_tape_is_refused(tmp_path, sources, number):
    root = tmp_path / "tapes"
    root.mkdir()
    (root / "not-a-tape").mkdir()
    before = snapshot(root)

    with pytest.raises(ImportRefused, match=number):
        import_take(root / number, [make_wav(sources)], ())

    assert snapshot(root) == before


def test_too_little_space_creates_no_take(tape, sources, free_space):
    source = make_wav(sources)
    free_space.free = source.stat().st_size + Limits().disk_margin_bytes - 1

    with pytest.raises(ImportRefused, match="disk space"):
        import_take(tape, [source], ())

    assert entries(tape) == []
    free_space.free += 1
    assert import_take(tape, [source], ())[1] is True


def test_import_is_refused_while_the_lock_is_held(tape, sources):
    with RecordingLock.acquire(tape.parent), pytest.raises(Busy):
        import_take(tape, [make_wav(sources)], ())

    assert entries(tape) == []


@pytest.mark.parametrize("linked", [False, True])
def test_the_library_lock_is_held_while_copying(tmp_path, sources, linked):
    root = tmp_path / "tapes"
    if linked:
        real = make_tape(tmp_path / "elsewhere", "001")
        root.mkdir()
        (root / "001").symlink_to(real)
    else:
        make_tape(root, "001")
    refusals = []

    def try_to_record():
        try:
            RecordingLock.acquire(root).release()
        except Busy:
            refusals.append(True)

    files = [make_wav(sources)]
    import_take(root / "001", files, (), fsync=once(try_to_record))

    assert refusals == [True]
    RecordingLock.acquire(root).release()  # let go afterwards


def test_command_imports_with_gaps(library, sources, capsys):
    make_tape(library, "001")
    files = [str(make_wav(sources, f"{n}.wav", seed=n)) for n in range(3)]

    code = main(["import", "001", *files, "--gap", "0.6", "--gap", "unknown"])

    record = load_take(library / "001" / "takes" / "01")
    assert code == 0
    assert [s.gap_before_s for s in record.segments] == [0.0, 0.6, None]
    assert "imported take 01 of tape 001" in capsys.readouterr().out


@pytest.mark.parametrize(
    "first, again, recorded",
    [
        (["0.6", "0"], ["unknown", "0"], "0.6, 0.0"),
        (["0.6", "0"], ["0.6", "1"], "0.6, 0.0"),
        (["0.6", "0"], [], "0.6, 0.0"),
        ([], ["0.6", "unknown"], "unknown, unknown"),
    ],
)
def test_command_warns_when_the_gaps_differ(
    library, sources, capsys, first, again, recorded
):
    make_tape(library, "001")
    files = [str(make_wav(sources, f"{n}.wav", seed=n)) for n in range(3)]
    command = ["import", "001", *files]
    assert main(command + gap_options(first)) == 0
    capsys.readouterr()
    before = snapshot(library)

    assert main(command + gap_options(again)) == 0

    output = capsys.readouterr()
    assert "already imported as take 01" in output.out
    assert output.err.startswith("warning: ")
    assert "gaps differ" in output.err
    assert f"recorded: {recorded}" in output.err
    assert snapshot(library) == before


@pytest.mark.parametrize(
    "first, again",
    [(["0.6"], ["0.60"]), (["0"], ["0.0"]), ([], []), ([], ["unknown"])],
)
def test_command_does_not_warn_about_the_same_gaps(
    library, sources, capsys, first, again
):
    make_tape(library, "001")
    command = ["import", "001", *(str(path) for path in two_files(sources))]
    assert main(command + gap_options(first)) == 0
    capsys.readouterr()

    assert main(command + gap_options(again)) == 0

    assert capsys.readouterr().err == ""


def test_command_fails_when_the_earlier_take_is_damaged(library, sources, capsys):
    make_tape(library, "001")
    command = ["import", "001", str(make_wav(sources))]
    assert main(command) == 0
    (library / "001/takes/01/seg-001.wav").unlink()
    capsys.readouterr()
    before = snapshot(library)

    assert main(command) == 1

    output = capsys.readouterr()
    assert "already imported" not in output.out
    assert output.err.startswith("error: ")
    assert "seg-001.wav is missing" in output.err
    assert snapshot(library) == before


def test_command_says_when_already_imported(library, sources, capsys):
    make_tape(library, "001")
    command = ["import", "001", str(make_wav(sources))]
    assert main(command) == 0
    capsys.readouterr()

    assert main(command) == 0

    out = capsys.readouterr().out
    assert "already imported as take 01" in out
    assert "nothing changed" in out


@pytest.mark.parametrize("number", ["002", "../001", "1"])
def test_command_refuses_unknown_tape(library, sources, capsys, number):
    make_tape(library, "001")
    before = snapshot(library)

    assert main(["import", number, str(make_wav(sources))]) == 1

    assert snapshot(library) == before
    assert capsys.readouterr().err.startswith("error: ")


def test_command_names_the_bad_file(library, sources, capsys):
    make_tape(library, "001")

    assert main(["import", "001", str(flawed(sources, "mono"))]) == 1

    assert "mono.wav" in capsys.readouterr().err


def test_command_reports_a_busy_library(library, sources, capsys):
    make_tape(library, "001")

    with RecordingLock.acquire(library):
        assert main(["import", "001", str(make_wav(sources))]) == 1

    assert "error: " in capsys.readouterr().err


@pytest.mark.parametrize("gap", ["-1", "nan", "inf", "soon"])
def test_command_rejects_a_bad_gap(library, sources, capsys, gap):
    make_tape(library, "001")
    files = [str(path) for path in two_files(sources)]

    with pytest.raises(SystemExit) as stopped:
        main(["import", "001", *files, "--gap", gap])

    assert stopped.value.code == 2
    assert "--gap" in capsys.readouterr().err
    assert entries(library / "001") == []


def test_a_file_under_a_take_number_is_passed_over(library, tape, sources):
    held = tape / "takes" / "01"
    held.write_text("mine")
    assert main(["import", "001", str(make_wav(sources))]) == 0
    assert load_take(tape / "takes" / "02").number == 2
    assert held.read_text() == "mine"
    assert sorted(entry.name for entry in (tape / "takes").iterdir()) == ["01", "02"]


def test_a_fifo_for_an_earlier_record_does_not_hold_up_an_import(
    library, sources, capsys, deadline
):
    tape = make_tape(library, "001")
    (tape / "takes" / "01").mkdir()
    os.mkfifo(tape / "takes" / "01" / "take.json")

    assert main(["import", "001", str(make_wav(sources))]) == 0

    assert load_take(tape / "takes" / "02").source == "imported"
