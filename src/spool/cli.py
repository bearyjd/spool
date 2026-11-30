"""The ``spool`` command."""

import argparse
import logging
import os
import sys
from pathlib import Path

from spool.audio import make_backend
from spool.audio.base import SourceError
from spool.card import Card, encode_card, save_new
from spool.fsutil import fsync_dir, write_json
from spool.library import STATE_FILE, LibraryError, is_spool_tape, tape_dir
from spool.limits import Limits
from spool.reconcile import reconcile
from spool.record_cmd import detect_container, terminal_io
from spool.record_cmd import record as record_tape
from spool.settings import CONFIG_FILE, Settings, load_settings
from spool.status import render_status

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


def _remove_made(folder: Path, made: tuple[Path, ...]) -> None:
    """Undo a failed creation: newest first, and never a folder holding anything."""
    for path in (*reversed(made), folder):
        try:
            if path.is_dir():
                path.rmdir()
            else:
                path.unlink(missing_ok=True)
        except OSError as error:
            print(
                f"warning: left {folder} behind, could not remove {path}: {error}",
                file=sys.stderr,
            )
            return


def _create_tape(folder: Path, card: Card) -> None:
    card_file, takes, state = (folder / n for n in ("card.toml", "takes", STATE_FILE))
    encode_card(card_file, card)  # a card that cannot be saved creates nothing
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.mkdir()  # fails if the folder appeared during the prompts
    made: tuple[Path, ...] = ()  # only what this run creates may be removed

    def record(path: Path) -> None:
        nonlocal made
        made = (*made, path)

    try:
        save_new(card_file, card)
        record(card_file)
        takes.mkdir()
        record(takes)
        # Written last: the state file is what makes the folder a tape.
        write_json(state, {"version": STATE_VERSION}, lambda: record(state))
    except BaseException:
        _remove_made(folder, made)
        raise
    fsync_dir(folder.parent)


def _new(settings: Settings, number: str) -> int:
    folder = tape_dir(settings.library, number)
    _refuse_taken(settings.library / number, number)
    label = input("label: ").strip()
    slides = _ask_yes_no("slides")
    _create_tape(folder, Card(number=number, label=label, slides=slides))
    print(f"Created tape {number}. Add details in {folder / 'card.toml'}")
    return 0


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _status(settings: Settings) -> int:
    for tape, record in reconcile(settings.library, report=_warn):
        _warn(
            f"tape {tape} take {record.number:02d} was interrupted; "
            "what could be recovered of it has been"
        )
    print(render_status(settings.library))
    return 0


def _record(settings: Settings, number: str) -> int:
    backend = make_backend(settings)
    # Should a thread log after the recording has ended, stderr must not get it.
    logging.getLogger().addHandler(logging.NullHandler())
    surroundings = terminal_io(sys.stdin.fileno(), sys.stdout, detect_container())
    return record_tape(number, settings, backend, surroundings, Limits())


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spool", description="Digitise cassettes.")
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="create a tape folder and its card")
    new.add_argument("number", help="three digits, such as 002")
    capture = commands.add_parser("record", help="record a new take of a tape")
    capture.add_argument("number", help="the number of an existing tape")
    commands.add_parser("status", help="show every tape, recovering unfinished takes")
    return parser


def main(argv: list[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    try:
        settings = load_settings(os.environ, Path(CONFIG_FILE).expanduser())
        if options.command == "status":
            return _status(settings)
        if options.command == "record":
            return _record(settings, options.number)
        return _new(settings, options.number)
    except KeyboardInterrupt:
        print("\ncancelled", file=sys.stderr)
        return CANCELLED_EXIT
    except EOFError:
        print("\nerror: input ended before the question was answered", file=sys.stderr)
        return ERROR_EXIT
    except (LibraryError, SourceError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return ERROR_EXIT


if __name__ == "__main__":
    sys.exit(main())
