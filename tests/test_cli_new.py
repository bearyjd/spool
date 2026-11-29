import io
import json
import os
import sys
from pathlib import Path

import pytest

from spool import cli, fsutil
from spool.card import Card, load_card
from spool.cli import main


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A temp library; HOME is moved so no real configuration is read."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SPOOL_LIBRARY", str(tmp_path / "tapes"))
    return tmp_path / "tapes"


def answers(monkeypatch, text):
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))


def snapshot(root):
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


def test_new_creates_card_and_state(library, monkeypatch, capsys):
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 0
    tape = library / "002"
    assert load_card(tape / "card.toml") == Card("002", "label", slides=True)
    assert json.loads((tape / "state").read_text()) == {"version": 1}
    assert (tape / "takes").is_dir() and list((tape / "takes").iterdir()) == []
    assert sorted(p.name for p in tape.iterdir()) == ["card.toml", "state", "takes"]
    out = capsys.readouterr().out
    assert "slides (y/n)" in out
    assert str(tape / "card.toml") in out


def test_new_asks_again_until_slides_is_y_or_n(library, monkeypatch):
    answers(monkeypatch, "label\nmaybe\n\nN\n")
    assert main(["new", "002"]) == 0
    assert load_card(library / "002" / "card.toml").slides is False


def test_new_refuses_foreign_folder(library, monkeypatch, capsys):
    (library / "002").mkdir(parents=True)
    (library / "002" / "side-a.bin").write_bytes(b"\x00\x01mine")
    before = snapshot(library)
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 1
    assert snapshot(library) == before
    assert "not a Spool tape" in capsys.readouterr().err
    assert sys.stdin.tell() == 0


@pytest.mark.parametrize("kind", ["empty folder", "file", "dangling link"])
def test_new_refuses_anything_else_at_that_number(library, monkeypatch, kind):
    library.mkdir()
    target = library / "002"
    if kind == "empty folder":
        target.mkdir()
    elif kind == "file":
        target.write_text("mine")
    else:
        target.symlink_to(library.parent / "gone")
    before = snapshot(library)
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 1
    assert snapshot(library) == before
    assert not (library.parent / "gone").exists()


def test_new_refuses_existing_tape(library, monkeypatch, capsys):
    answers(monkeypatch, "first\nn\n")
    assert main(["new", "002"]) == 0
    before = snapshot(library)
    answers(monkeypatch, "second\ny\n")
    assert main(["new", "002"]) == 1
    assert snapshot(library) == before
    assert "already exists" in capsys.readouterr().err


def test_new_does_not_take_over_a_folder_created_during_the_prompts(library, monkeypatch):
    def reply(prompt=""):
        (library / "002").mkdir(parents=True, exist_ok=True)
        return "y"

    monkeypatch.setattr("builtins.input", reply)
    assert main(["new", "002"]) == 1
    assert list((library / "002").iterdir()) == []


def test_new_rejects_a_bad_number(library, capsys):
    assert main(["new", "2"]) == 1
    assert not library.exists()
    assert "three digits" in capsys.readouterr().err


def test_new_refuses_a_library_inside_a_checkout(library, tmp_path, capsys):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "repo" / "pyproject.toml").write_text('[project]\nname = "spool"\n')
    library.symlink_to(tmp_path / "repo")
    before = snapshot(tmp_path)
    assert main(["new", "002"]) == 1
    assert snapshot(tmp_path) == before
    assert "source checkout" in capsys.readouterr().err


@pytest.mark.parametrize("typed", ["", "label\n"])
def test_new_with_input_closed_creates_nothing(library, monkeypatch, typed):
    answers(monkeypatch, typed)
    assert main(["new", "002"]) == 1
    assert not library.exists()


def test_new_interrupted_at_a_prompt_creates_nothing(library, monkeypatch):
    def interrupt(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)
    assert main(["new", "002"]) == 130
    assert not library.exists()


def assert_number_is_free_again(library, monkeypatch):
    assert not os.path.lexists(library / "002")
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 0
    assert (library / "002" / "state").is_file()


def test_new_with_unencodable_label_leaves_nothing(library, monkeypatch, capsys):
    # What input() returns for undecodable bytes under surrogateescape.
    answers(monkeypatch, "bad \udcff\ny\n")
    assert main(["new", "002"]) == 1
    assert not library.exists()
    err = capsys.readouterr().err
    assert "error:" in err and "card.toml" in err
    assert_number_is_free_again(library, monkeypatch)


def no_space(*_args, **_kwargs):
    raise OSError(28, "No space left on device")


def break_card(patch):
    patch.setattr(os, "fsync", no_space)


def break_card_folder_sync(patch):
    patch.setattr("spool.card.fsync_dir", no_space)


def break_takes(patch):
    real_mkdir = Path.mkdir

    def mkdir(path, *args, **kwargs):
        if path.name == "takes":
            no_space()
        real_mkdir(path, *args, **kwargs)

    patch.setattr(Path, "mkdir", mkdir)


def break_state(patch):
    patch.setattr(os, "replace", no_space)


def break_state_after_replace(patch):
    # Only write_json uses this name, so the card is still saved.
    patch.setattr(fsutil, "fsync_dir", no_space)


@pytest.mark.parametrize(
    "broken",
    [
        break_card,
        break_card_folder_sync,
        break_takes,
        break_state,
        break_state_after_replace,
    ],
)
def test_new_failed_write_leaves_no_folder(library, monkeypatch, capsys, broken):
    answers(monkeypatch, "label\ny\n")
    with monkeypatch.context() as patch:
        broken(patch)
        assert main(["new", "002"]) == 1
    assert "No space left" in capsys.readouterr().err
    assert_number_is_free_again(library, monkeypatch)


@pytest.mark.parametrize("step", ["os.replace", "spool.card.fsync_dir"])
def test_new_interrupted_while_writing_leaves_no_folder(library, monkeypatch, step):
    def interrupt(*_args):
        raise KeyboardInterrupt

    answers(monkeypatch, "label\ny\n")
    with monkeypatch.context() as patch:
        patch.setattr(step, interrupt)
        assert main(["new", "002"]) == 130
    assert_number_is_free_again(library, monkeypatch)


def test_new_cleanup_keeps_a_file_it_did_not_create(library, monkeypatch, capsys):
    def intrude(*_args):
        (library / "002" / "other").write_text("theirs")
        no_space()

    monkeypatch.setattr(os, "replace", intrude)
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 1
    assert snapshot(library / "002") == {"other": b"theirs"}
    err = capsys.readouterr().err
    assert "No space left" in err and "could not remove" in err


def test_new_cleanup_keeps_a_state_file_it_did_not_create(library, monkeypatch):
    def intrude(_source, target):
        Path(target).write_text("theirs")
        no_space()

    monkeypatch.setattr(os, "replace", intrude)
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 1
    assert snapshot(library / "002") == {"state": b"theirs"}


def test_new_cleanup_keeps_a_card_it_did_not_create(library, monkeypatch):
    real_save = cli.save_new

    def save_after_someone_else(path, card):
        path.write_text("theirs")
        real_save(path, card)

    monkeypatch.setattr(cli, "save_new", save_after_someone_else)
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 1
    assert snapshot(library / "002") == {"card.toml": b"theirs"}


def test_new_reports_a_broken_config(library, tmp_path, capsys):
    config = tmp_path / "home" / ".config" / "spool" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text("library = \n")
    assert main(["new", "002"]) == 1
    assert "config.toml" in capsys.readouterr().err


def test_command_is_required(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2
