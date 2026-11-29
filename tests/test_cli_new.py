import io
import json
import os
import sys

import pytest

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


def test_new_reports_a_failed_write(library, monkeypatch, capsys):
    def fail(_fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", fail)
    answers(monkeypatch, "label\ny\n")
    assert main(["new", "002"]) == 1
    assert "No space left" in capsys.readouterr().err
    assert not (library / "002" / "state").exists()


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
