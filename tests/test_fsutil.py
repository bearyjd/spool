import os
import stat

import pytest

from spool.fsutil import fsync_dir, read_json, write_json


def names(folder):
    return sorted(entry.name for entry in folder.iterdir())


def test_write_json_round_trips_and_replaces(tmp_path):
    path = tmp_path / "state"
    write_json(path, {"version": 1})
    write_json(path, {"version": 2, "label": "Año"})
    assert read_json(path) == {"version": 2, "label": "Año"}
    assert names(tmp_path) == ["state"]


def test_write_json_syncs_file_before_replace_and_folder_after(tmp_path, monkeypatch):
    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        events.append("folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    def replace(source, target):
        assert os.path.dirname(source) == str(tmp_path)
        events.append("replace")
        real_replace(source, target)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    write_json(tmp_path / "state", {"version": 1})
    assert events == ["file", "replace", "folder"]


def test_on_replace_is_called_only_once_the_content_is_in_place(tmp_path, monkeypatch):
    path = tmp_path / "state"
    seen = []

    def fail(*_args):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="No space left"):
            write_json(path, {"version": 1}, on_replace=lambda: seen.append("early"))
    monkeypatch.setattr("spool.fsutil.fsync_dir", fail)
    with pytest.raises(OSError, match="No space left"):
        write_json(path, {"version": 1}, on_replace=lambda: seen.append(read_json(path)))
    assert seen == [{"version": 1}]


@pytest.mark.parametrize("failing", ["fsync", "replace"])
def test_failed_write_leaves_no_temp_file_and_keeps_the_old_one(
    tmp_path, monkeypatch, failing
):
    path = tmp_path / "state"
    write_json(path, {"version": 1})

    def fail(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, failing, fail)
    with pytest.raises(OSError, match="No space left"):
        write_json(path, {"version": 2})
    assert names(tmp_path) == ["state"]
    assert read_json(path) == {"version": 1}


def test_unserialisable_data_leaves_nothing(tmp_path):
    with pytest.raises(TypeError):
        write_json(tmp_path / "state", {"when": object()})
    assert names(tmp_path) == []


@pytest.mark.parametrize("text", ["{", "[1, 2]"])
def test_read_json_names_a_bad_file(tmp_path, text):
    path = tmp_path / "state"
    path.write_text(text)
    with pytest.raises(ValueError, match="state"):
        read_json(path)


def test_fsync_dir_reports_a_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        fsync_dir(tmp_path / "missing")


def test_read_json_reports_nesting_too_deep_to_read_as_bad_content(tmp_path):
    path = tmp_path / "state"
    path.write_text('{"a": ' * 100_000 + "1" + "}" * 100_000)
    with pytest.raises(ValueError, match="state: not valid JSON"):
        read_json(path)


def fifo(path):
    os.mkfifo(path)


def device(path):
    path.symlink_to(os.devnull)  # a device that ends at once, if it is ever read


@pytest.mark.parametrize("make", [fifo, device])
def test_read_json_refuses_what_is_not_a_file_without_waiting(
    tmp_path, deadline, make
):
    make(tmp_path / "state")
    with pytest.raises(OSError, match="state is not a regular file"):
        read_json(tmp_path / "state")


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_read_json_reads_a_linked_file(tmp_path, link):
    write_json(tmp_path / "real", {"version": 1})
    link(tmp_path / "real", tmp_path / "state")
    assert read_json(tmp_path / "state") == {"version": 1}
