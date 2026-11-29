"""Level envelope of a capture, measured by ffmpeg in short blocks.

The input must be a WAV file. ffmpeg only reads it. Its output is parsed line by line, so memory use
does not depend on the length of the capture.
"""

import math
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from spool.wav import StaleHeader, find_stale_header

FFMPEG = "ffmpeg"
SAMPLE_RATE = 48_000
BLOCK_SECONDS = 0.25
BLOCK_FRAMES = int(SAMPLE_RATE * BLOCK_SECONDS)
HIGHPASS_HZ = 20  # removes the DC offset some capture devices add
FLOOR_DB = -120.0  # stands in for digital silence (-inf) and undefined levels
ERROR_TAIL_CHARS = 500

_FILTERS = ",".join(
    (
        f"highpass=f={HIGHPASS_HZ}",
        f"aresample={SAMPLE_RATE}",
        f"asetnsamples=n={BLOCK_FRAMES}:p=0",
        (
            "astats=metadata=1:reset=1"
            ":measure_perchannel=RMS_level+Peak_level:measure_overall=none"
        ),
        "ametadata=mode=print:file=-",
    )
)


class SideDetectorError(Exception):
    """A problem that can be explained to the person running the detector."""


class MissingFileError(SideDetectorError):
    pass


class MissingFfmpegError(SideDetectorError):
    pass


class UnreadableAudioError(SideDetectorError):
    pass


@dataclass(frozen=True)
class Block:
    """Levels of one block in dBFS."""

    rms_left: float
    rms_right: float
    peak_left: float
    peak_right: float


def _level(text: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise UnreadableAudioError(f"unexpected level from ffmpeg: {text!r}") from error
    return max(value, FLOOR_DB) if math.isfinite(value) else FLOOR_DB


def _block(levels: dict[str, float]) -> Block:
    """Build a block from one frame's values. Mono input is used for both sides."""
    try:
        rms_left = levels["1.RMS_level"]
        peak_left = levels.get("1.Peak_level", rms_left)
    except KeyError as error:
        raise UnreadableAudioError("ffmpeg reported no level for a block") from error
    return Block(
        rms_left=rms_left,
        rms_right=levels.get("2.RMS_level", rms_left),
        peak_left=peak_left,
        peak_right=levels.get("2.Peak_level", peak_left),
    )


def parse_blocks(lines: Iterable[str]) -> Iterator[Block]:
    """Parse the output of ffmpeg's ``ametadata=mode=print``."""
    levels: dict[str, float] = {}
    for line in lines:
        if line.startswith("frame:"):
            if levels:
                yield _block(levels)
            levels = {}
        elif line.startswith("lavfi.astats."):
            key, _, value = line.strip().removeprefix("lavfi.astats.").partition("=")
            levels = {**levels, key: _level(value)}
    if levels:
        yield _block(levels)


def _command(executable: str, path: Path, ignore_length: bool) -> list[str]:
    return [
        executable,
        "-nostdin", "-hide_banner", "-nostats", "-loglevel", "error",
        # Only ever open local files, whatever the input claims to be.
        "-protocol_whitelist", "file",
        # Never guess the format: a playlist named .wav must not open other files.
        "-f", "wav",
        *(("-ignore_length", "1") if ignore_length else ()),
        "-i", f"file:{path}",
        "-map", "0:a:0",
        "-af", _FILTERS,
        "-f", "null", "-",
    ]


def _check_header(path: Path) -> StaleHeader | None:
    try:
        return find_stale_header(path)
    except OSError as error:
        raise UnreadableAudioError(f"could not read audio from {path}: {error}") from error


def _tail(errors: IO[bytes]) -> str:
    errors.seek(0)
    return errors.read().decode(errors="replace").strip()[-ERROR_TAIL_CHARS:]


def iter_blocks(
    path: Path, warn: Callable[[str], object] = warnings.warn
) -> Iterator[Block]:
    """Stream the level envelope of the first audio stream in ``path``.

    Problems that leave a usable but doubtful result are passed to ``warn``.
    """
    if not path.is_file():
        raise MissingFileError(f"no such file: {path}")
    executable = shutil.which(FFMPEG)
    if executable is None:
        raise MissingFfmpegError(f"{FFMPEG} was not found; install it and try again")
    stale = _check_header(path)
    if stale is not None:
        warn(
            f"the WAV header claims {stale.claimed_seconds:.2f} s of audio but the "
            f"file holds {stale.held_seconds:.2f} s; analysing the whole file"
        )
    # stderr goes to a file: an unread pipe could fill up and stall ffmpeg.
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(
            _command(executable, path, ignore_length=stale is not None),
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            errors="replace",
        ) as process:
            count = 0
            try:
                for block in parse_blocks(process.stdout or ()):
                    count += 1
                    yield block
                process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
        detail = _tail(errors)
        if process.returncode != 0:
            raise UnreadableAudioError(f"could not read audio from {path}: {detail}")
    if count == 0:
        raise UnreadableAudioError(f"no audio found in {path}")
    if detail:
        warn(f"ffmpeg reported errors, so the analysis may be incomplete: {detail}")
