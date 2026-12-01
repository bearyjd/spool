"""The tape card: ``card.toml``, written once by Spool and then edited by hand."""

import os
import tomllib
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path

import tomli_w

from spool.fsutil import fsync_dir, open_regular

TAPE_MINUTES_RANGE = (1, 180)
EXAMPLE_TAPE_MINUTES = 60  # shown in the commented-out line of a new card
LIST_KEYS = ("people", "places", "languages")


@dataclass(frozen=True)
class Card:
    number: str
    label: str
    title: str = ""
    date: str = ""
    people: tuple[str, ...] = ()
    places: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    content: str = ""
    tape_minutes: int | None = None
    slides: bool = False
    notes: str = ""


def _problem(key: str, value: object) -> str | None:
    """What is wrong with one card value, or None."""
    if key == "tape_minutes":
        low, high = TAPE_MINUTES_RANGE
        # An exact type check: true and 60.0 are not lengths.
        valid = value is None or (type(value) is int and low <= value <= high)
        expected = f"a whole number from {low} to {high}"
    elif key == "slides":
        valid, expected = isinstance(value, bool), "true or false"
    elif key in LIST_KEYS:
        valid = isinstance(value, list | tuple) and all(
            isinstance(item, str) for item in value
        )
        expected = 'a list of text, such as ["one", "two"]'
    else:
        valid, expected = isinstance(value, str), "text in quotes"
    return None if valid else f"must be {expected}, not {value!r}"


def _check(path: Path, values: dict) -> None:
    for key, value in values.items():
        problem = _problem(key, value)
        if problem is not None:
            raise ValueError(f"{path}: {key} {problem}")


def _render(card: Card) -> str:
    return "".join(
        # Only an unknown tape length is None.
        f"# {key} = {EXAMPLE_TAPE_MINUTES}\n"
        if value is None
        else tomli_w.dumps({key: value})
        for key, value in asdict(card).items()
    )


def encode_card(path: Path, card: Card) -> bytes:
    """The bytes of a valid card. Writes nothing; errors name ``path``."""
    _check(path, asdict(card))
    try:
        return _render(card).encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{path}: text that is not valid UTF-8: {error}") from error


def save_new(path: Path, card: Card) -> None:
    """Create the card durably. An existing file is never overwritten."""
    content = encode_card(path, card)
    file = path.open("xb")
    try:
        with file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        fsync_dir(path.parent)
    except BaseException:
        path.unlink(missing_ok=True)  # only ever the file created just above
        raise


def load_card(path: Path) -> Card:
    """Read and validate a card. Errors name the file and the key."""
    try:
        with open_regular(path) as file:
            data = tomllib.load(file)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    for field in fields(Card):
        if field.default is MISSING and field.name not in data:
            raise ValueError(f"{path}: {field.name} is missing")
    known = {f.name: data[f.name] for f in fields(Card) if f.name in data}
    _check(path, known)
    lists = {key: tuple(known[key]) for key in LIST_KEYS if key in known}
    return Card(**{**known, **lists})
