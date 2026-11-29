"""Check a WAV header's idea of the audio length against the file itself.

A capture that is still being written, or was cut off, can claim less audio
than it holds, or more. Extra chunks, short zero padding and a final tag after
the audio are different, healthy cases, and must not be read as audio.
"""

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

RIFF_HEADER_BYTES = 12
CHUNK_HEADER = struct.Struct("<4sI")
BYTE_RATE_OFFSET = 8  # within the "fmt " chunk
PRINTABLE = range(0x20, 0x7F)
TAG_BLOCK_BYTES = 128  # an ID3v1 tag, which comes last in a file
TAG_MARK = b"TAG"
MAX_ZERO_PADDING_BYTES = 4096  # a longer run of zeros may be silent audio


@dataclass(frozen=True)
class StaleHeader:
    """A header that claims less audio than the file may go on to hold."""

    claimed_seconds: float
    held_seconds: float  # if everything after the audio's start is audio
    unclaimed_bytes: int  # after the claimed audio; they may not be audio


@dataclass(frozen=True)
class OverclaimingHeader:
    """A header that claims more audio than the file holds."""

    claimed_seconds: float
    held_seconds: float


HeaderProblem = StaleHeader | OverclaimingHeader


def _chunk_at(file: BinaryIO, position: int) -> tuple[bytes, int] | None:
    file.seek(position)
    header = file.read(CHUNK_HEADER.size)
    if len(header) < CHUNK_HEADER.size:
        return None
    name, size = CHUNK_HEADER.unpack(header)
    return name, size


def _is_padding_or_tag(file: BinaryIO, position: int, length: int) -> bool:
    """Whether the rest is short zero padding, a final TAG block, or both."""
    if length - position >= TAG_BLOCK_BYTES:
        file.seek(length - TAG_BLOCK_BYTES)
        if file.read(len(TAG_MARK)) == TAG_MARK:
            length -= TAG_BLOCK_BYTES
    if length - position > MAX_ZERO_PADDING_BYTES:
        return False
    file.seek(position)
    rest = file.read(length - position)
    return rest.count(0) == len(rest)


def _only_chunks_follow(
    file: BinaryIO, position: int, length: int, allow_padding: bool
) -> bool:
    """Whether the rest of the file is whole chunks (a few spare bytes allowed).

    With ``allow_padding``, padding or a tag may end it too.
    """
    while length - position >= CHUNK_HEADER.size:
        if allow_padding and _is_padding_or_tag(file, position, length):
            return True
        chunk = _chunk_at(file, position)
        if chunk is None or any(byte not in PRINTABLE for byte in chunk[0]):
            return False
        end = position + CHUNK_HEADER.size + chunk[1]
        if end > length:
            return False
        position = end + chunk[1] % 2
    return True


def _inspect(file: BinaryIO, length: int) -> HeaderProblem | None:
    header = file.read(RIFF_HEADER_BYTES)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        return None
    position, byte_rate = RIFF_HEADER_BYTES, 0
    while (chunk := _chunk_at(file, position)) is not None:
        name, size = chunk
        body = position + CHUNK_HEADER.size
        if name == b"fmt ":
            file.seek(body + BYTE_RATE_OFFSET)
            byte_rate = int.from_bytes(file.read(4), "little")
        elif name == b"data":
            if byte_rate == 0:
                return None
            claimed, held = size / byte_rate, (length - body) / byte_rate
            if size > length - body:  # a missing pad byte alone is not short
                return OverclaimingHeader(claimed, held)
            # A header claiming no audio was never finished: nothing is padding.
            end = body + size + size % 2
            if _only_chunks_follow(file, end, length, allow_padding=size > 0):
                return None
            return StaleHeader(claimed, held, length - body - size)
        position = body + size + size % 2
    return None


def find_header_problem(path: Path) -> HeaderProblem | None:
    """Describe how a header's audio length disagrees with the file.

    Returns None for a sound header, and for anything this cannot parse: ffmpeg
    reports those itself. Raises OSError if the file cannot be read.
    """
    with path.open("rb") as file:
        return _inspect(file, os.fstat(file.fileno()).st_size)


def find_stale_header(path: Path) -> StaleHeader | None:
    """Describe a header that claims less audio than the file goes on to hold.

    Returns None otherwise, including for a header that claims too much: that one
    hides nothing from readers. Raises OSError if the file cannot be read.
    """
    problem = find_header_problem(path)
    return problem if isinstance(problem, StaleHeader) else None
