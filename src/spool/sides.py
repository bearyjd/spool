"""Propose where an auto-reverse player switched sides in a tape capture.

This module only proposes. It never cuts or changes audio.

    python -m spool.sides FILE [--tape-minutes N] [--json]
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

from spool.envelope import BLOCK_SECONDS, Block, SideDetectorError, iter_blocks
from spool.scoring import (
    BALANCE_CONTEXT_SECONDS,
    Evidence,
    balance_change,
    count_transients,
    format_time,
    score,
    timing_evidence,
    validate_tape_minutes,
)

QUIET_RMS_DB = -45.0  # a block is quiet when both channels are below this
MAX_TRANSIENT_SECONDS = 1.0  # louder runs up to this long stay inside a gap
MIN_GAP_SECONDS = 4.0
MAX_GAP_SECONDS = 30.0  # anything longer is blank tape
MIN_STEADY_QUIET_SECONDS = 1.5  # a gap needs one unbroken stretch this long
MAX_INTERRUPTED_FRACTION = 0.35
PROGRAMME_WINDOW_SECONDS = 30.0
MIN_PROGRAMME_SECONDS = 10.0  # sustained audio needed within that window
ERROR_EXIT = 2


def _count(seconds: float) -> int:
    return round(seconds / BLOCK_SECONDS)


@dataclass(frozen=True)
class Candidate:
    """A proposed side switch. Times are seconds from the start of the file."""

    gap_start: float
    gap_end: float
    previous_side_end: float
    next_side_start: float
    duration: float
    transient_count: int
    balance_change_db: float | None
    timing_fit: float | None
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class _Span:
    start: int  # block indices, end exclusive
    end: int

    def __len__(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class _Timeline:
    blocks: tuple[Block, ...]
    loud: tuple[bool, ...]
    sustained: tuple[bool, ...]  # loud for too long to be a transient: programme

    def programme(self, start: int, end: int) -> tuple[Block, ...]:
        start = max(start, 0)
        pairs = zip(self.blocks[start:end], self.sustained[start:end])
        return tuple(block for block, is_programme in pairs if is_programme)

    def has_programme(self, start: int, end: int) -> bool:
        return len(self.programme(start, end)) >= _count(MIN_PROGRAMME_SECONDS)


def _runs(flags: Sequence[bool]) -> list[tuple[bool, _Span]]:
    result, start = [], 0
    for flag, group in groupby(flags):
        end = start + sum(1 for _ in group)
        result.append((flag, _Span(start, end)))
        start = end
    return result


def _timeline(blocks: tuple[Block, ...]) -> _Timeline:
    loud = tuple(max(b.rms_left, b.rms_right) >= QUIET_RMS_DB for b in blocks)
    sustained: list[bool] = []
    for is_loud, span in _runs(loud):
        long_enough = len(span) > _count(MAX_TRANSIENT_SECONDS)
        sustained.extend([is_loud and long_enough] * len(span))
    return _Timeline(blocks, loud, tuple(sustained))


def _is_flip_like(timeline: _Timeline, gap: _Span) -> bool:
    if not _count(MIN_GAP_SECONDS) <= len(gap) <= _count(MAX_GAP_SECONDS):
        return False
    inside = timeline.loud[gap.start : gap.end]
    steadiest = max(len(span) for is_loud, span in _runs(inside) if not is_loud)
    return (
        steadiest >= _count(MIN_STEADY_QUIET_SECONDS)
        and sum(inside) / len(gap) <= MAX_INTERRUPTED_FRACTION
    )


def _gaps(timeline: _Timeline) -> list[_Span]:
    """Flip-like quiet stretches with programme before them.

    A stretch touching either end of the file has an unknown length, and nothing
    shows that the player switched there, so it is never proposed. At the start,
    the demand for earlier programme already rules it out.
    """
    window = _count(PROGRAMME_WINDOW_SECONDS)
    return [
        gap
        # Between two stretches of programme, a gap starts and ends quiet.
        for is_programme, gap in _runs(timeline.sustained)
        if not is_programme
        and gap.end < len(timeline.blocks)
        and _is_flip_like(timeline, gap)
        and timeline.has_programme(gap.start - window, gap.start)
    ]


def _evidence(
    timeline: _Timeline, gap: _Span, first_programme: int, tape_minutes: float | None
) -> Evidence:
    context = _count(BALANCE_CONTEXT_SECONDS)
    loud = timeline.loud[gap.start : gap.end]
    elapsed = (gap.start - first_programme) * BLOCK_SECONDS
    return Evidence(
        duration=len(gap) * BLOCK_SECONDS,
        transient_count=count_transients(timeline.blocks[gap.start : gap.end], loud),
        interrupted_fraction=sum(loud) / len(gap),
        followed_by_programme=timeline.has_programme(
            gap.end, gap.end + _count(PROGRAMME_WINDOW_SECONDS)
        ),
        balance_change_db=balance_change(
            timeline.programme(gap.start - context, gap.start),
            timeline.programme(gap.end, gap.end + context),
        ),
        timing=None if tape_minutes is None else timing_evidence(elapsed, tape_minutes),
    )


def _candidate(gap: _Span, evidence: Evidence) -> Candidate:
    start, end = gap.start * BLOCK_SECONDS, gap.end * BLOCK_SECONDS
    confidence, reasons = score(evidence)
    change = evidence.balance_change_db
    return Candidate(
        gap_start=start,
        gap_end=end,
        # Generous cuts: both sides keep the whole gap, so no audio is lost.
        previous_side_end=end,
        next_side_start=start,
        duration=evidence.duration,
        transient_count=evidence.transient_count,
        balance_change_db=None if change is None else round(change, 1),
        timing_fit=None if evidence.timing is None else round(evidence.timing.fit, 3),
        score=confidence,
        reasons=reasons,
    )


def propose(
    blocks: Sequence[Block], tape_minutes: float | None = None
) -> tuple[Candidate, ...]:
    """Rank the likely side switches in a level envelope, best first."""
    validate_tape_minutes(tape_minutes)
    timeline = _timeline(tuple(blocks))
    first = next((i for i, flag in enumerate(timeline.sustained) if flag), 0)
    candidates = (
        _candidate(gap, _evidence(timeline, gap, first, tape_minutes))
        for gap in _gaps(timeline)
    )
    return tuple(sorted(candidates, key=lambda c: (-c.score, c.gap_start)))


def detect_sides(
    path: str | Path, tape_minutes: float | None = None
) -> tuple[Candidate, ...]:
    """Read a capture and propose its side switches. The file is not changed."""
    validate_tape_minutes(tape_minutes)
    return propose(tuple(iter_blocks(Path(path))), tape_minutes)


def _describe(rank: int, candidate: Candidate) -> str:
    lines = [
        (
            f"{rank}. score {candidate.score:.2f}  quiet gap "
            f"{format_time(candidate.gap_start)} to {format_time(candidate.gap_end)}"
        ),
        f"   previous side ends   {format_time(candidate.previous_side_end)}",
        f"   next side starts     {format_time(candidate.next_side_start)}",
        *(f"   - {reason}" for reason in candidate.reasons),
    ]
    return "\n".join(lines)


def _report(candidates: tuple[Candidate, ...], as_json: bool) -> str:
    if as_json:
        return json.dumps({"candidates": [asdict(c) for c in candidates]}, indent=2)
    if not candidates:
        return "No side switch proposed."
    return "\n".join(_describe(rank, c) for rank, c in enumerate(candidates, start=1))


def _tape_minutes(text: str) -> float:
    try:
        value = float(text)
        validate_tape_minutes(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"expected a positive number of minutes, not {text!r}"
        ) from error
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spool.sides",
        description=(
            "Propose where an auto-reverse player switched sides. "
            "Nothing is cut or changed."
        ),
    )
    parser.add_argument("file", type=Path, help="stereo capture to read")
    parser.add_argument(
        "--tape-minutes",
        type=_tape_minutes,
        metavar="N",
        help="total tape length (60 for a C60), used as timing evidence",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    try:
        candidates = detect_sides(options.file, options.tape_minutes)
    except SideDetectorError as error:
        print(f"error: {error}", file=sys.stderr)
        return ERROR_EXIT
    print(_report(candidates, options.json))
    return 0


if __name__ == "__main__":
    sys.exit(main())
