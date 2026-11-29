"""Synthetic audio for the tests. Nothing here comes from a real recording."""

import random
import sys
import wave
from array import array
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from spool.envelope import BLOCK_SECONDS, Block

FULL_SCALE = 32767
UNIFORM_CREST = 3**0.5  # peak / RMS of uniform noise
UNIFORM_CREST_DB = 4.77
SILENT_DB = -120.0
PROGRAMME_DB = -25.0
FLOOR_DB = -62.0
SPIKE_FRAMES = 4


@dataclass(frozen=True)
class Seg:
    seconds: float
    left: float
    right: float | None = None
    spike: float | None = None  # short peak in dBFS at the start of each block


def programme(seconds: float, left: float = PROGRAMME_DB, right: float | None = None) -> Seg:
    return Seg(seconds, left, right)


def quiet(seconds: float, level: float = FLOOR_DB) -> Seg:
    return Seg(seconds, level)


@cache
def _noise(db: float, frames: int, seed: int) -> tuple[int, ...]:
    if db <= SILENT_DB:
        return (0,) * frames
    amplitude = min(FULL_SCALE, round(10 ** (db / 20) * FULL_SCALE * UNIFORM_CREST))
    rng = random.Random(seed)
    return tuple(rng.randint(-amplitude, amplitude) for _ in range(frames))


@cache
def _chunk(left: float, right: float, spike: float | None, frames: int) -> bytes:
    samples = array("h", [0]) * (frames * 2)
    samples[0::2] = array("h", _noise(left, frames, 1))
    samples[1::2] = array("h", _noise(right, frames, 2))
    if spike is not None:
        peak = round(10 ** (spike / 20) * FULL_SCALE)
        middle = frames // 2
        for offset in range(SPIKE_FRAMES):
            value = peak if offset % 2 == 0 else -peak
            samples[2 * (middle + offset)] = value
            samples[2 * (middle + offset) + 1] = value
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def write_wav(path: Path, segments: list[Seg], rate: int = 8000) -> Path:
    frames = round(rate * BLOCK_SECONDS)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        for seg in segments:
            right = seg.left if seg.right is None else seg.right
            chunk = _chunk(seg.left, right, seg.spike, frames)
            out.writeframes(chunk * round(seg.seconds / BLOCK_SECONDS))
    return path


def blocks(*segments: Seg) -> tuple[Block, ...]:
    """Envelope blocks built directly, for long timelines without audio."""
    result: list[Block] = []
    for seg in segments:
        right = seg.left if seg.right is None else seg.right
        peak_left = seg.spike if seg.spike is not None else seg.left + UNIFORM_CREST_DB
        peak_right = seg.spike if seg.spike is not None else right + UNIFORM_CREST_DB
        block = Block(seg.left, right, peak_left, peak_right)
        result.extend([block] * round(seg.seconds / BLOCK_SECONDS))
    return tuple(result)
