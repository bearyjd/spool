"""Propose where an auto-reverse player switched sides in a tape capture.

This module only proposes. It never cuts or changes audio.

    python -m spool.sides FILE [--tape-minutes N] [--json]
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from warnings import warn

from spool.envelope import BLOCK_SECONDS, Block, SideDetectorError, iter_blocks
from spool.scoring import (
    BALANCE_CONTEXT_SECONDS,
    TAPE_MINUTES_RANGE,
    Evidence,
    Timing,
    balance_change,
    count_transients,
    format_time,
    score,
    timing_evidence,
    validate_tape_minutes,
)
from spool.timeline import (
    PROGRAMME_WINDOW_SECONDS,
    Span,
    Timeline,
    build_timeline,
    count_blocks,
    find_gaps,
    programme_start,
)
from spool.wav import StaleHeader

ERROR_EXIT = 2
UNCLAIMED_REASON = (
    "+0.00 depends on bytes after the claimed audio, which may not be audio"
)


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
    # True if bytes past the header's claimed audio decided any of the above.
    depends_on_unclaimed_bytes: bool = False


@dataclass(frozen=True)
class Analysis:
    """Everything found in one capture. Times are seconds from its start."""

    analysed_seconds: float
    programme_start: float | None  # one of the references for side timing
    warnings: tuple[str, ...]
    candidates: tuple[Candidate, ...]


def _timing(
    gap: Span, gaps: Sequence[Span], anchor: int | None, tape_minutes: float | None
) -> Timing | None:
    if tape_minutes is None:
        return None
    return timing_evidence(
        gap.start * BLOCK_SECONDS,
        None if anchor is None else anchor * BLOCK_SECONDS,
        tuple(other.start * BLOCK_SECONDS for other in gaps if other != gap),
        tape_minutes,
    )


def _evidence(timeline: Timeline, gap: Span, timing: Timing | None) -> Evidence:
    context = count_blocks(BALANCE_CONTEXT_SECONDS)
    loud = timeline.loud[gap.start : gap.end]
    return Evidence(
        duration=len(gap) * BLOCK_SECONDS,
        transient_count=count_transients(timeline.blocks[gap.start : gap.end], loud),
        interrupted_fraction=sum(loud) / len(gap),
        followed_by_programme=timeline.has_programme(
            gap.end, gap.end + count_blocks(PROGRAMME_WINDOW_SECONDS)
        ),
        balance_change_db=balance_change(
            timeline.programme(gap.start - context, gap.start),
            timeline.programme(gap.end, gap.end + context),
        ),
        timing=timing,
    )


def _candidate(gap: Span, evidence: Evidence) -> Candidate:
    start, end = gap.start * BLOCK_SECONDS, gap.end * BLOCK_SECONDS
    confidence, reasons = score(evidence)
    change = evidence.balance_change_db
    fit = None if evidence.timing is None else evidence.timing.fit
    return Candidate(
        gap_start=start,
        gap_end=end,
        # Generous cuts: both sides keep the whole gap, so no audio is lost.
        previous_side_end=end,
        next_side_start=start,
        duration=evidence.duration,
        transient_count=evidence.transient_count,
        balance_change_db=None if change is None else round(change, 1),
        timing_fit=None if fit is None else round(fit, 3),
        score=confidence,
        reasons=reasons,
    )


def _analyse_blocks(
    blocks: tuple[Block, ...], tape_minutes: float | None, warnings: tuple[str, ...]
) -> Analysis:
    timeline = build_timeline(blocks)
    anchor = programme_start(timeline)
    gaps = find_gaps(timeline)
    candidates = (
        _candidate(
            gap, _evidence(timeline, gap, _timing(gap, gaps, anchor, tape_minutes))
        )
        for gap in gaps
    )
    return Analysis(
        analysed_seconds=len(blocks) * BLOCK_SECONDS,
        programme_start=None if anchor is None else anchor * BLOCK_SECONDS,
        warnings=warnings,
        candidates=tuple(sorted(candidates, key=lambda c: (-c.score, c.gap_start))),
    )


def _mark_unclaimed(
    analysis: Analysis,
    claimed: tuple[Block, ...],
    tape_minutes: float | None,
) -> Analysis:
    """Mark the candidates that the claimed audio alone does not give as they are."""
    supported = _analyse_blocks(claimed, tape_minutes, ()).candidates
    candidates = tuple(
        candidate
        if candidate in supported
        else replace(
            candidate,
            reasons=(*candidate.reasons, UNCLAIMED_REASON),
            depends_on_unclaimed_bytes=True,
        )
        for candidate in analysis.candidates
    )
    return replace(analysis, candidates=candidates)


def propose(
    blocks: Sequence[Block], tape_minutes: float | None = None
) -> tuple[Candidate, ...]:
    """Rank the likely side switches in a level envelope, best first."""
    validate_tape_minutes(tape_minutes)
    return _analyse_blocks(tuple(blocks), tape_minutes, ()).candidates


def analyse(path: str | Path, tape_minutes: float | None = None) -> Analysis:
    """Read a WAV capture and report on it. The file is not changed."""
    validate_tape_minutes(tape_minutes)
    warnings: list[str] = []
    stale: list[StaleHeader] = []
    blocks = tuple(iter_blocks(Path(path), warnings.append, stale.append))
    analysis = _analyse_blocks(blocks, tape_minutes, tuple(warnings))
    if not stale:
        return analysis
    # Only whole blocks inside the claim are free of the bytes after it.
    claimed = blocks[: int(stale[0].claimed_seconds / BLOCK_SECONDS)]
    return _mark_unclaimed(analysis, claimed, tape_minutes)


def detect_sides(
    path: str | Path, tape_minutes: float | None = None
) -> tuple[Candidate, ...]:
    """Propose the side switches in a WAV capture.

    Doubts about the result are issued as Python warnings; ``analyse`` returns
    them instead.
    """
    analysis = analyse(path, tape_minutes)
    for message in analysis.warnings:
        warn(message, stacklevel=2)
    return analysis.candidates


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


def _report(analysis: Analysis, as_json: bool, timed: bool) -> str:
    if as_json:
        return json.dumps(asdict(analysis), indent=2)
    anchor = analysis.programme_start
    basis = (
        "Timing uses the spacing between switches and the time since"
        if timed
        else "Timing is counted from"
    )
    header = [
        f"Analysed {format_time(analysis.analysed_seconds)} of audio.",
        f"{basis} the first sustained programme: "
        + ("none found" if anchor is None else format_time(anchor)),
    ]
    proposals = [
        _describe(rank, candidate)
        for rank, candidate in enumerate(analysis.candidates, start=1)
    ]
    return "\n".join([*header, *(proposals or ["No side switch proposed."])])


def _tape_minutes(text: str) -> float:
    try:
        value = float(text)
        validate_tape_minutes(value)
    except ValueError as error:
        low, high = TAPE_MINUTES_RANGE
        raise argparse.ArgumentTypeError(
            f"expected minutes between {low:g} and {high:g}, not {text!r}"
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
    parser.add_argument("file", type=Path, help="stereo WAV capture to read")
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
        analysis = analyse(options.file, options.tape_minutes)
    except SideDetectorError as error:
        print(f"error: {error}", file=sys.stderr)
        return ERROR_EXIT
    for warning in analysis.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(_report(analysis, options.json, options.tape_minutes is not None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
