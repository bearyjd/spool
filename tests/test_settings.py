from pathlib import Path

import pytest

from spool.settings import Settings, load_settings


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def config(folder: Path, text: str) -> Path:
    path = folder / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_without_environment_or_config(home):
    settings = load_settings({}, home / "missing.toml")
    assert settings == Settings(library=home / "Music" / "tapes")
    assert (settings.usb_id, settings.serial) == ("2034:0105", "IM10000001")


def test_config_beats_default(home):
    path = config(home, 'library = "~/elsewhere"\nusb_id = "1111:2222"\nserial = "X1"\n')
    assert load_settings({}, path) == Settings(home / "elsewhere", "1111:2222", "X1")


def test_environment_beats_config(home):
    path = config(home, 'library = "/from/config"\nserial = "X1"\n')
    settings = load_settings({"SPOOL_LIBRARY": "~/from-env"}, path)
    assert settings.library == home / "from-env"
    assert settings.serial == "X1"


def test_empty_environment_value_is_ignored(home):
    path = config(home, 'library = "/from/config"\n')
    assert load_settings({"SPOOL_LIBRARY": ""}, path).library == Path("/from/config")


def test_broken_config_names_the_file(home):
    path = config(home, "library = \n")
    with pytest.raises(ValueError, match="config.toml"):
        load_settings({}, path)


@pytest.mark.parametrize("key", ["library", "usb_id", "serial"])
@pytest.mark.parametrize("value", ["7", '""'])
def test_bad_config_value_names_file_and_key(home, key, value):
    path = config(home, f"{key} = {value}\n")
    with pytest.raises(ValueError, match=rf"config\.toml.*{key}"):
        load_settings({}, path)
