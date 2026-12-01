import os
import tomllib

import pytest

from spool.card import Card, load_card, save_new


def test_card_round_trips_quotes_and_unicode(tmp_path):
    card = Card("002", 'Año "uno" \\ due')
    save_new(tmp_path / "card.toml", card)
    assert load_card(tmp_path / "card.toml") == card


def test_full_card_round_trips(tmp_path):
    card = Card(
        number="007",
        label="line one\nline two",
        title="A title",
        date="about 1985",
        people=("Ana", "Bo"),
        places=("here",),
        languages=("en", "it"),
        content="mixed",
        tape_minutes=90,
        slides=True,
        notes="tab\there \x7f",
    )
    save_new(tmp_path / "card.toml", card)
    assert load_card(tmp_path / "card.toml") == card


def test_unknown_tape_length_is_a_commented_out_line(tmp_path):
    path = tmp_path / "card.toml"
    save_new(path, Card("002", "x"))
    text = path.read_text(encoding="utf-8")
    assert any(line.startswith("# tape_minutes") for line in text.splitlines())
    assert "tape_minutes" not in tomllib.loads(text)
    assert load_card(path).tape_minutes is None


def test_uncommented_tape_length_loads(tmp_path):
    path = tmp_path / "card.toml"
    save_new(path, Card("002", "x"))
    path.write_text(path.read_text().replace("# tape_minutes", "tape_minutes"))
    assert load_card(path).tape_minutes == 60


def test_save_new_never_overwrites(tmp_path):
    path = tmp_path / "card.toml"
    path.write_text("mine")
    with pytest.raises(FileExistsError):
        save_new(path, Card("002", "x"))
    assert path.read_text() == "mine"


def test_failed_save_leaves_no_partial_card(tmp_path, monkeypatch):
    def fail(_fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="No space left"):
        save_new(tmp_path / "card.toml", Card("002", "x"))
    assert list(tmp_path.iterdir()) == []


def test_failed_folder_sync_leaves_no_card(tmp_path, monkeypatch):
    def fail(_path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("spool.card.fsync_dir", fail)
    with pytest.raises(OSError, match="No space left"):
        save_new(tmp_path / "card.toml", Card("002", "x"))
    assert list(tmp_path.iterdir()) == []


def test_unencodable_text_creates_no_card(tmp_path):
    with pytest.raises(ValueError):
        save_new(tmp_path / "card.toml", Card("002", "bad \udcff"))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", [0, -1, 181, "sixty", True, 60.0])
def test_save_new_rejects_bad_tape_length(tmp_path, bad):
    with pytest.raises(ValueError, match="tape_minutes"):
        save_new(tmp_path / "card.toml", Card("002", "x", tape_minutes=bad))
    assert list(tmp_path.iterdir()) == []


def written(tmp_path, text):
    path = tmp_path / "card.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("bad", [0, -1, 181, "sixty"])
def test_card_rejects_bad_tape_length(tmp_path, bad):
    value = f'"{bad}"' if isinstance(bad, str) else bad
    path = written(tmp_path, f'number = "002"\nlabel = "x"\ntape_minutes = {value}\n')
    with pytest.raises(ValueError, match=r"card\.toml.*tape_minutes"):
        load_card(path)


@pytest.mark.parametrize("good", [1, 180])
def test_card_accepts_tape_length_limits(tmp_path, good):
    path = written(tmp_path, f'number = "002"\nlabel = "x"\ntape_minutes = {good}\n')
    assert load_card(path).tape_minutes == good


@pytest.mark.parametrize("bad", ["true", "60.0"])
def test_card_rejects_non_integer_tape_length(tmp_path, bad):
    path = written(tmp_path, f'number = "002"\nlabel = "x"\ntape_minutes = {bad}\n')
    with pytest.raises(ValueError, match="tape_minutes"):
        load_card(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("number", "2"),
        ("label", "7"),
        ("date", "1985-06-01"),
        ("people", '"Ana"'),
        ("places", "[1]"),
        ("slides", '"no"'),
    ],
)
def test_card_rejects_wrong_types(tmp_path, key, value):
    fields = {"number": '"002"', "label": '"x"', key: value}
    path = written(tmp_path, "".join(f"{k} = {v}\n" for k, v in fields.items()))
    with pytest.raises(ValueError, match=rf"card\.toml.*{key}"):
        load_card(path)


@pytest.mark.parametrize("key", ["number", "label"])
def test_card_requires_number_and_label(tmp_path, key):
    fields = {"number": '"002"', "label": '"x"'}
    del fields[key]
    path = written(tmp_path, "".join(f"{k} = {v}\n" for k, v in fields.items()))
    with pytest.raises(ValueError, match=rf"card\.toml.*{key}"):
        load_card(path)


def test_broken_card_names_the_file(tmp_path):
    with pytest.raises(ValueError, match=r"card\.toml"):
        load_card(written(tmp_path, "label = \n"))


def fifo(path):
    os.mkfifo(path)


def device(path):
    path.symlink_to(os.devnull)  # a device that ends at once, if it is ever read


@pytest.mark.parametrize("make", [fifo, device])
def test_a_card_that_is_not_a_file_is_refused_without_waiting(
    tmp_path, deadline, make
):
    make(tmp_path / "card.toml")
    with pytest.raises(OSError, match=r"card\.toml is not a regular file"):
        load_card(tmp_path / "card.toml")


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_a_linked_card_is_read(tmp_path, link):
    card = Card("002", "label")
    save_new(tmp_path / "real.toml", card)
    link(tmp_path / "real.toml", tmp_path / "card.toml")
    assert load_card(tmp_path / "card.toml") == card
