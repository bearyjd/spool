"""Where the library is and which player to record from."""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

CONFIG_FILE = "~/.config/spool/config.toml"
DEFAULT_LIBRARY = "~/Music/tapes"
LIBRARY_VARIABLE = "SPOOL_LIBRARY"
CONFIG_KEYS = ("library", "usb_id", "serial")


@dataclass(frozen=True)
class Settings:
    library: Path
    usb_id: str = "2034:0105"
    serial: str = "IM10000001"


def _read_config(path: Path) -> dict[str, str]:
    """The known keys of the configuration file; a missing file has none."""
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError:
        return {}
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    found = {key: data[key] for key in CONFIG_KEYS if key in data}
    for key, value in found.items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"{path}: {key} must be non-empty text in quotes")
    return found


def load_settings(env: Mapping[str, str], config_path: Path) -> Settings:
    """``SPOOL_LIBRARY`` beats the configuration file, which beats the default."""
    config = _read_config(config_path)
    library = env.get(LIBRARY_VARIABLE) or config.get("library", DEFAULT_LIBRARY)
    return Settings(**{**config, "library": Path(library).expanduser()})
