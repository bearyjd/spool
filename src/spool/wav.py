"""Check a WAV header's idea of the audio length against the file itself.

A capture that is still being written, or was cut off, can claim less audio
than it holds. Extra chunks after the audio are a different, healthy case, and
must not be read as audio.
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


@dataclass(frozen=True)
class StaleHeader:
    claimed_seconds: float
    held_seconds: float


def _chunk_at(file: BinaryIO, position: int) -> tuple[bytes, int] | None:
    file.seek(position)
    header = file.read(CHUNK_HEADER.size)
    if len(header) < CHUNK_HEADER.size:
        return None
    name, size = CHUNK_HEADER.unpack(header)
    return name, size


def _only_chunks_follow(file: BinaryIO, position: int, length: int) -> bool:
    """Whether the rest of the file is whole chunks (a few spare bytes allowed)."""
    while length - position >= CHUNK_HEADER.size:
        chunk = _chunk_at(file, position)
        if chunk is None or any(byte not in PRINTABLE for byte in chunk[0]):
            return False
        end = position + CHUNK_HEADER.size + chunk[1]
        if end > length:
            return False
        position = end + chunk[1] % 2
    return True


def _inspect(file: BinaryIO, length: int) -> StaleHeader | None:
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
            end = body + size + size % 2
            if byte_rate == 0 or _only_chunks_follow(file, end, length):
                return None
            return StaleHeader(size / byte_rate, (length - body) / byte_rate)
        position = body + size + size % 2
    return None


def find_stale_header(path: Path) -> StaleHeader | None:
    """Describe a header that claims less audio than the file goes on to hold.

    Returns None for a sound header, and for anything this cannot parse: ffmpeg
    reports those itself. Raises OSError if the file cannot be read.
    """
    with path.open("rb") as file:
        return _inspect(file, os.fstat(file.fileno()).st_size)
