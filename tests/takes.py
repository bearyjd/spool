"""Tapes and takes made from synthetic bytes, for the take, recovery and status tests."""

import json
from pathlib import Path

from spool.limits import BYTES_PER_FRAME, RATE
from spool.take import (
    RECORD_FILE,
    Segment,
    TakeRecord,
    create_take_dir,
    save_take,
    segment_name,
)
from spool.wav import WavWriter

HEADER_BYTES = 44


def pcm(frames):
    return bytes(index % 251 for index in range(frames * BYTES_PER_FRAME))


def make_tape(root: Path, number: str = "002") -> Path:
    tape = root / number
    (tape / "takes").mkdir(parents=True)
    (tape / "state").write_text('{"version": 1}\n')
    return tape


def unfinished_segment(folder: Path, position: int, frames: int) -> Path:
    """A segment as a killed process leaves it: the header claims no audio."""
    path = folder / segment_name(position)
    WavWriter(path, lambda: 0.0, 2.0).append(pcm(frames))
    return path


def finished_segment(folder: Path, position: int, frames: int) -> Segment:
    path = folder / segment_name(position)
    writer = WavWriter(path, lambda: 0.0, 2.0)
    writer.append(pcm(frames))
    writer.close()
    return Segment(path.name, frames, 0.0 if position == 1 else None)


def dead_take(tape: Path, number: int = 1, frames: int = RATE) -> Path:
    """A take whose recorder died: still ``recording``, one open segment."""
    folder = create_take_dir(tape, number)
    segment = Segment(segment_name(1), 0, 0.0)
    save_take(folder, TakeRecord(number, "recorded", "recording", segments=(segment,)))
    unfinished_segment(folder, 1, frames)
    return folder


def snapshot(root: Path) -> dict:
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


# From depths that read but cannot be written back to depths that cannot be read.
NESTING_DEPTHS = (400, 700, 1000, 3000, 100_000)


def nest_calibration(folder: Path, depth: int) -> None:
    """Give the take's record a value nested ``depth`` deep."""
    path = folder / RECORD_FILE
    data = json.loads(path.read_text()) | {"calibration": "HERE"}
    nested = '{"a": ' * depth + "1" + "}" * depth
    path.write_text(json.dumps(data).replace('"HERE"', nested))


def damage(folder: Path, **changes) -> None:
    """Change values in the take's record, escaping whatever JSON must."""
    path = folder / RECORD_FILE
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))
