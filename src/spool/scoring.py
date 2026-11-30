"""Evidence about one quiet gap, turned into a confidence score and reasons."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from spool.envelope import BLOCK_SECONDS, Block

BALANCE_CONTEXT_SECONDS = 60.0
MIN_BALANCE_SECONDS = 5.0
BALANCE_CHANGE_DB = 4.0
TRANSIENT_PEAK_RISE_DB = 12.0  # above the median peak of the gap
TRANSIENT_MIN_PEAK_DB = -40.0
MAX_PLAUSIBLE_TRANSIENTS = 8
HEAVY_INTERRUPTION_FRACTION = 0.25
TYPICAL_GAP_SECONDS = (5.0, 15.0)
SIDE_STRETCH = (0.98, 1.09)  # measured sides ran up to about 8 percent long
TIMING_FALLOFF = 0.05  # of one nominal side, outside the stretch window
FIT_TIE_DIGITS = 9  # fits equal to this many decimal places are a tie
MAX_SIDE_MULTIPLE = 4
TAPE_MINUTES_RANGE = (1.0, 600.0)

BASE_SCORE = 0.30
TYPICAL_LENGTH_SCORE = 0.20
UNUSUAL_LENGTH_SCORE = 0.05
FOLLOWING_PROGRAMME_SCORE = 0.10
TRANSIENT_SCORE = 0.10
BALANCE_SCORE = 0.10
INTERRUPTION_PENALTY = 0.10
TIMING_BONUS = 0.20
TIMING_PENALTY = 0.15


@dataclass(frozen=True)
class Timing:
    fit: float | None  # best over all references; None with nothing to measure from
    points: float
    reason: str


@dataclass(frozen=True)
class _Distance:
    """The time from one reference to a gap, judged against whole sides."""

    fit: float  # 1 inside the expected window, 0 well away from it
    reason: str


@dataclass(frozen=True)
class Evidence:
    duration: float
    transient_count: int
    interrupted_fraction: float  # share of the gap above the quiet level
    followed_by_programme: bool
    balance_change_db: float | None
    timing: Timing | None


def format_time(seconds: float) -> str:
    hundredths = round(seconds * 100)
    minutes, hundredths = divmod(hundredths, 6000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{hundredths / 100:05.2f}"


def count_transients(gap: Sequence[Block], loud: Sequence[bool]) -> int:
    """Count separate bursts inside a gap, by loudness or by peak excursion.

    The first and last blocks are skipped: they can hold the edge of programme.
    """
    peaks = [max(block.peak_left, block.peak_right) for block in gap]
    threshold = max(median(peaks) + TRANSIENT_PEAK_RISE_DB, TRANSIENT_MIN_PEAK_DB)
    flags = [is_loud or peak >= threshold for peak, is_loud in zip(peaks, loud)]
    inner = flags[1:-1]
    return sum(flag and not before for before, flag in zip([False, *inner], inner))


def _balance(programme: Sequence[Block]) -> float | None:
    if len(programme) * BLOCK_SECONDS < MIN_BALANCE_SECONDS:
        return None
    return median(block.rms_left - block.rms_right for block in programme)


def balance_change(before: Sequence[Block], after: Sequence[Block]) -> float | None:
    """Change in left minus right level between programme before and after."""
    first, second = _balance(before), _balance(after)
    if first is None or second is None:
        return None
    return abs(second - first)


def _judge(seconds: float, reference: str, expected: str, side: float) -> _Distance:
    """Compare a distance with whole numbers of sides."""

    def outside(multiple: int) -> float:
        low, high = (multiple * side * factor for factor in SIDE_STRETCH)
        return max(low - seconds, seconds - high, 0.0)

    multiple = min(range(1, MAX_SIDE_MULTIPLE + 1), key=outside)
    fit = max(0.0, 1.0 - outside(multiple) / (side * TIMING_FALLOFF))
    length = multiple * side
    verdict = "fits" if fit == 1 else "is near" if fit > 0 else "is far from"
    reason = (
        f"{format_time(seconds)} {reference} {verdict} the expected side "
        f"{expected} {multiple} x {format_time(side)} "
        f"({(seconds - length) / length:+.1%})"
    )
    return _Distance(fit, reason)


def _distances(
    gap_start: float,
    programme_start: float | None,
    other_starts: Sequence[float],
    side: float,
) -> tuple[_Distance, ...]:
    """Every usable reference, the preferred one first when two fit equally."""
    from_programme: tuple[_Distance, ...] = ()
    if programme_start is not None and programme_start < gap_start:
        elapsed = gap_start - programme_start
        from_programme = (_judge(elapsed, "after programme start", "end", side),)
    from_gaps = tuple(
        _judge(
            abs(gap_start - other),
            f"{'after' if other < gap_start else 'before'} the gap at "
            f"{format_time(other)}",
            "spacing",
            side,
        )
        for other in sorted(other_starts)
    )
    return (*from_programme, *from_gaps)


def timing_evidence(
    gap_start: float,
    programme_start: float | None,
    other_starts: Sequence[float],
    tape_minutes: float,
) -> Timing:
    """Compare a gap's distances to its references with whole numbers of sides.

    The capture may start anywhere on the tape, so the other gaps count as much
    as the programme start. With no other gap to compare spacing with, timing
    can add points but never takes any away. All times are seconds.
    """
    distances = _distances(
        gap_start, programme_start, other_starts, tape_minutes * 60 / 2
    )
    # max keeps the first of a tie. Rounding stops float noise from breaking one.
    best = max(
        distances,
        key=lambda distance: round(distance.fit, FIT_TIE_DIGITS),
        default=None,
    )
    lone = "no other switch to compare with"
    if best is None:  # every other gap is a reference, so there is none
        return Timing(None, 0.0, f"{lone}: no programme start before this gap")
    points = best.fit * (TIMING_BONUS + TIMING_PENALTY) - TIMING_PENALTY
    if other_starts or points > 0:
        return Timing(best.fit, points, best.reason)
    return Timing(best.fit, 0.0, f"{lone}: {best.reason}")


def validate_tape_minutes(tape_minutes: float | None) -> None:
    if tape_minutes is None:
        return
    low, high = TAPE_MINUTES_RANGE
    # The comparison is also false for NaN.
    if not low <= tape_minutes <= high:
        raise ValueError(
            f"tape minutes must be between {low:g} and {high:g}, not {tape_minutes}"
        )


def _parts(evidence: Evidence) -> list[tuple[float, str]]:
    """Each piece of evidence as (score contribution, reason)."""
    low, high = TYPICAL_GAP_SECONDS
    typical = low <= evidence.duration <= high
    length = "a typical" if typical else "an unusual"
    parts = [
        (BASE_SCORE, "programme audio runs into the quiet gap"),
        (
            TYPICAL_LENGTH_SCORE if typical else UNUSUAL_LENGTH_SCORE,
            f"{evidence.duration:.2f} s is {length} switch-over length",
        ),
    ]
    if evidence.followed_by_programme:
        parts.append((FOLLOWING_PROGRAMME_SCORE, "programme resumes after the gap"))
    else:
        parts.append((0.0, "little programme follows the gap"))
    count = evidence.transient_count
    plausible = 0 < count <= MAX_PLAUSIBLE_TRANSIENTS
    parts.append(
        (TRANSIENT_SCORE if plausible else 0.0, f"short transients in the gap: {count}")
    )
    if evidence.interrupted_fraction > HEAVY_INTERRUPTION_FRACTION:
        share = f"{evidence.interrupted_fraction:.0%}"
        parts.append((-INTERRUPTION_PENALTY, f"{share} of the gap is not quiet"))
    return [*parts, *_balance_parts(evidence), *_timing_parts(evidence)]


def _balance_parts(evidence: Evidence) -> list[tuple[float, str]]:
    change = evidence.balance_change_db
    if change is None:
        return [(0.0, "left/right balance could not be compared")]
    points = BALANCE_SCORE if change >= BALANCE_CHANGE_DB else 0.0
    return [(points, f"left/right balance changes by {change:.1f} dB")]


def _timing_parts(evidence: Evidence) -> list[tuple[float, str]]:
    timing = evidence.timing
    return [] if timing is None else [(timing.points, timing.reason)]


def score(evidence: Evidence) -> tuple[float, tuple[str, ...]]:
    parts = _parts(evidence)
    total = min(1.0, max(0.0, sum(points for points, _ in parts)))
    reasons = tuple(f"{points:+.2f} {reason}" for points, reason in parts)
    return round(total, 3), reasons
