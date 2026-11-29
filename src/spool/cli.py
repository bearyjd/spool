"""The ``spool`` command."""

import argparse
import os
import sys
from pathlib import Path

from spool.card import Card, save_new
from spool.fsutil import fsync_dir, write_json
from spool.library import STATE_FILE, LibraryError, is_spool_tape, tape_dir
from spool.settings import CONFIG_FILE, Settings, load_settings

STATE_VERSION = 1
ERROR_EXIT = 1
CANCELLED_EXIT = 130


def _ask_yes_no(question: str) -> bool:
    while True:
        answer = input(f"{question} (y/n): ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


def _refuse_taken(entry: Path, number: str) -> None:
    """Refuse a number that already has anything at all in the library."""
    if not os.path.lexists(entry):
        return
    if is_spool_tape(entry):
        raise LibraryError(f"tape {number} already exists at {entry}; nothing changed")
    raise LibraryError(f"{entry} exists and is not a Spool tape; nothing changed")


def _create_tape(folder: Path, card: Card) -> None:
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir()  # fails if the folder appeared during the prompts
    save_new(folder / "card.toml", card)
    (folder / "takes").mkdir()
    # Written last: the state file is what makes the folder a tape.
    write_json(folder / STATE_FILE, {"version": STATE_VERSION})
    fsync_dir(folder.parent)


def _new(settings: Settings, number: str) -> int:
    folder = tape_dir(settings.library, number)
    _refuse_taken(settings.library / number, number)
    label = input("label: ").strip()
    slides = _ask_yes_no("slides")
    _create_tape(folder, Card(number=number, label=label, slides=slides))
    print(f"Created tape {number}. Add details in {folder / 'card.toml'}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spool", description="Digitise cassettes.")
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="create a tape folder and its card")
    new.add_argument("number", help="three digits, such as 002")
    return parser


def main(argv: list[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    try:
        settings = load_settings(os.environ, Path(CONFIG_FILE).expanduser())
        return _new(settings, options.number)
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return CANCELLED_EXIT
    except EOFError:
        print("\nerror: input ended before the question was answered", file=sys.stderr)
        return ERROR_EXIT
    except (LibraryError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return ERROR_EXIT


if __name__ == "__main__":
    sys.exit(main())
