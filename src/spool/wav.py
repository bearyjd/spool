"""WAV files: writing capture segments that survive a crash, and checking headers.

A segment being captured has a header claiming no audio until it is closed or
recovered; the audio is in the file as soon as it has been appended.

A capture that is still being written, or was cut off, can claim less audio
than it holds, or more. Extra chunks, short zero padding and a final tag after
the audio are different, healthy cases, and must not be read as audio.
"""

import errno
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from spool.fsutil import fsync_dir
from spool.limits import BYTES_PER_FRAME, CHANNELS, RATE

# The only layout a segment has: RIFF, a 16-byte "fmt " chunk, then "data".
HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")
RIFF_OVERHEAD = HEADER.size - 8  # what the RIFF size counts besides the audio
FMT_BYTES = 16
PCM_FORMAT = 1
EXTENSIBLE_FORMAT = 0xFFFE  # the real format is named by a sub-format GUID
PCM_SUBFORMAT = bytes.fromhex("0100000000001000800000aa00389b71")
EXTENSIBLE_FMT_BYTES = 40
SUBFORMAT_OFFSET = 24  # within an extensible "fmt " chunk
BITS_PER_SAMPLE = BYTES_PER_FRAME // CHANNELS * 8
MAX_DATA_BYTES = (0xFFFFFFFF - RIFF_OVERHEAD) // BYTES_PER_FRAME * BYTES_PER_FRAME

RIFF_HEADER_BYTES = 12
FORMAT_TAG = struct.Struct("<H")  # the first field of a "fmt " chunk
CHUNK_HEADER = struct.Struct("<4sI")
RATE_FIELDS = struct.Struct("<IIH")  # sample rate, byte rate, block align
RATE_FIELDS_OFFSET = 4  # within the "fmt " chunk
PRINTABLE = range(0x20, 0x7F)
TAG_BLOCK_BYTES = 128  # an ID3v1 tag, which comes last in a file
TAG_MARK = b"TAG"
MAX_ZERO_PADDING_BYTES = 4096  # a longer run of zeros may be silent audio
# Chunks that hold audio: after the first "data" chunk, readers pass over them.
AUDIO_CHUNK_NAMES = (b"data", b"RIFF", b"RF64")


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


def _is_pcm(file: BinaryIO, body: int, size: int) -> bool:
    """Whether the "fmt " chunk of ``size`` bytes at ``body`` describes PCM."""
    file.seek(body)
    tag = file.read(FORMAT_TAG.size)
    if tag == FORMAT_TAG.pack(PCM_FORMAT):
        return True
    if tag != FORMAT_TAG.pack(EXTENSIBLE_FORMAT) or size < EXTENSIBLE_FMT_BYTES:
        return False
    file.seek(body + SUBFORMAT_OFFSET)
    return file.read(len(PCM_SUBFORMAT)) == PCM_SUBFORMAT


def _byte_rate(file: BinaryIO, body: int, size: int) -> int:
    """The byte rate the "fmt " chunk at ``body`` gives, or 0 if it gives none.

    A byte rate left at 0 is derived from the sample rate and the block align.
    For PCM a stated rate below the derived one is not believed either: it would
    overstate how long the claimed audio is.
    """
    is_pcm = _is_pcm(file, body, size)
    file.seek(body + RATE_FIELDS_OFFSET)
    fields = file.read(RATE_FIELDS.size)
    if len(fields) < RATE_FIELDS.size:
        return 0
    sample_rate, byte_rate, block_align = RATE_FIELDS.unpack(fields)
    derived = sample_rate * block_align
    return max(byte_rate, derived) if is_pcm else byte_rate or derived


def _inspect(
    file: BinaryIO, length: int, unstated_byte_rate: int
) -> HeaderProblem | None:
    header = file.read(RIFF_HEADER_BYTES)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        return None
    position, byte_rate = RIFF_HEADER_BYTES, 0
    while (chunk := _chunk_at(file, position)) is not None:
        name, size = chunk
        body = position + CHUNK_HEADER.size
        if name == b"fmt ":
            byte_rate = _byte_rate(file, body, size)
        elif name == b"data":
            byte_rate = byte_rate or unstated_byte_rate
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


def find_header_problem(
    path: Path, unstated_byte_rate: int = 0
) -> HeaderProblem | None:
    """Describe how a header's audio length disagrees with the file.

    A header whose byte rate is neither stated nor derivable is checked only if
    ``unstated_byte_rate`` gives one. Returns None for a sound header, and for
    anything this cannot check. Raises OSError if the file cannot be read.
    """
    with path.open("rb") as file:
        return _inspect(file, os.fstat(file.fileno()).st_size, unstated_byte_rate)


def find_stale_header(path: Path, unstated_byte_rate: int = 0) -> StaleHeader | None:
    """Describe a header that claims less audio than the file goes on to hold.

    Returns None otherwise, including for a header that claims too much: that one
    hides nothing from readers. ``unstated_byte_rate`` is as for
    ``find_header_problem``. Raises OSError if the file cannot be read.
    """
    problem = find_header_problem(path, unstated_byte_rate)
    return problem if isinstance(problem, StaleHeader) else None


def _no_frame_size(file: BinaryIO) -> bool:
    header = file.read(RIFF_HEADER_BYTES)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        return False
    position, unstated = RIFF_HEADER_BYTES, False
    while (chunk := _chunk_at(file, position)) is not None:
        name, size = chunk
        body = position + CHUNK_HEADER.size
        if name == b"data":
            return unstated
        if name == b"fmt ":
            file.seek(body + RATE_FIELDS_OFFSET)
            fields = file.read(RATE_FIELDS.size)
            if len(fields) == RATE_FIELDS.size:
                _, byte_rate, block_align = RATE_FIELDS.unpack(fields)
                unstated = byte_rate == 0 and block_align == 0
        position = body + size + size % 2
    return False


def states_no_frame_size(path: Path) -> bool:
    """Whether the header gives neither a byte rate nor a block align.

    Nothing then says how long the claimed audio is, so ``find_header_problem``
    checks such a header only when it is given a rate. Raises OSError if the file
    cannot be read.
    """
    with path.open("rb") as file:
        return _no_frame_size(file)


def _audio_chunk_name_at(file: BinaryIO, position: int) -> str | None:
    chunk = _chunk_at(file, position)
    if chunk is None or chunk[0] not in AUDIO_CHUNK_NAMES:
        return None
    return chunk[0].decode("ascii")


def _later_audio_chunk(file: BinaryIO) -> str | None:
    header = file.read(RIFF_HEADER_BYTES)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        return None
    position, past_audio = RIFF_HEADER_BYTES, False
    while (chunk := _chunk_at(file, position)) is not None:
        name, size = chunk
        if past_audio:
            if name in AUDIO_CHUNK_NAMES:
                return name.decode("ascii")
            if any(byte not in PRINTABLE for byte in name):
                return None
        past_audio = past_audio or name == b"data"
        end = position + CHUNK_HEADER.size + size
        # The pad byte of an odd length is sometimes left out.
        if past_audio and size % 2 and (found := _audio_chunk_name_at(file, end)):
            return found
        position = end + size % 2
    return None


def find_later_audio_chunk(path: Path) -> str | None:
    """The name of a chunk holding more audio after the first "data" chunk.

    That is a second "data" chunk or a whole appended file, which a reader of the
    first "data" chunk never reaches. Returns None if the chunks after the audio
    lead to none. Raises OSError if the file cannot be read.
    """
    with path.open("rb") as file:
        return _later_audio_chunk(file)


def _header(data_bytes: int) -> bytes:
    return HEADER.pack(
        b"RIFF", RIFF_OVERHEAD + data_bytes, b"WAVE",
        b"fmt ", FMT_BYTES, PCM_FORMAT, CHANNELS, RATE,
        RATE * BYTES_PER_FRAME, BYTES_PER_FRAME, BITS_PER_SAMPLE,
        b"data", data_bytes,
    )  # fmt: skip


def _fixed_fields(header: bytes) -> bytes:
    """Everything in a header except the two sizes."""
    return header[:4] + header[8:-4]


def _whole_frame_bytes(file_size: int) -> int:
    return (file_size - HEADER.size) // BYTES_PER_FRAME * BYTES_PER_FRAME


def _make_consistent(descriptor: int) -> int:
    """Drop a trailing partial frame and patch the header; return the audio bytes."""
    data_bytes = _whole_frame_bytes(os.fstat(descriptor).st_size)
    os.ftruncate(descriptor, HEADER.size + data_bytes)
    if os.pwrite(descriptor, _header(data_bytes), 0) != HEADER.size:
        raise OSError(errno.EIO, "the WAV header was only partly written")
    return data_bytes


class UnsyncedError(OSError):
    """Appended audio is all in the file, but syncing it to disk failed.

    The audio must never be appended again: that would duplicate it. ``errno`` is
    that of the failed sync.
    """


class WavWriter:
    """One capture segment, written unbuffered and synced every ``flush_s``.

    The file must not exist yet. It and its folder entry are durable once the
    writer is made. No more audio is taken after any ``close``, or after an
    ``append`` that did not put all its audio in the file; an ``append`` that
    only failed to sync (``UnsyncedError``) leaves the writer open. ``close``
    may be repeated until it succeeds.
    """

    def __init__(
        self,
        path: Path,
        now: Callable[[], float],
        flush_s: float,
        fsync: Callable[[int], object] = os.fsync,
        write: Callable[[int, bytes], int] = os.write,
    ) -> None:
        self._path, self._now, self._flush_s = path, now, flush_s
        self._fsync, self._write = fsync, write
        self._frames = 0  # kept once the file is closed
        self._appendable = True
        self._descriptor: int | None = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666
        )
        try:
            self._write_all(_header(0))
            self._fsync(self._descriptor)
            fsync_dir(path.parent, self._fsync)
        except BaseException:
            # Made just now and holding no audio.
            os.close(self._descriptor)
            path.unlink(missing_ok=True)
            raise
        self._synced_at = now()

    @property
    def frames(self) -> int:
        """Whole frames in the file."""
        if self._descriptor is None:
            return self._frames
        size = os.fstat(self._descriptor).st_size
        return _whole_frame_bytes(size) // BYTES_PER_FRAME

    def append(self, pcm: bytes) -> None:
        """Add whole frames, then sync if ``flush_s`` has passed.

        After an ``OSError`` of either kind, never append the same audio again:

        - ``UnsyncedError``: all of ``pcm`` is in the file but may not be on
          disk. The writer stays open for the audio that follows, and a later
          ``append`` or ``close`` tries the sync again.
        - any other ``OSError``: ``pcm`` is not all in the file, though part of
          it may be. No more audio is taken; ``close`` the writer.

        Raises ValueError, writing nothing, if ``pcm`` is not whole frames or
        the writer takes no more audio.
        """
        if not self._appendable:
            raise ValueError(f"{self._path}: this segment takes no more audio")
        if len(pcm) % BYTES_PER_FRAME:
            raise ValueError(f"{self._path}: {len(pcm)} bytes are not whole frames")
        # Stays false unless all of pcm gets into the file: audio after part of
        # a frame would be shifted out of place.
        self._appendable = False
        if self.frames * BYTES_PER_FRAME + len(pcm) > MAX_DATA_BYTES:
            raise OSError(errno.EFBIG, "segment too large for a WAV", str(self._path))
        self._write_all(pcm)
        self._appendable = True
        self._sync_if_due()

    def close(self) -> int:
        """Finish the header, make everything durable and return the frames."""
        self._appendable = False
        if self._descriptor is not None:
            data_bytes = _make_consistent(self._descriptor)
            self._fsync(self._descriptor)
            fsync_dir(self._path.parent, self._fsync)
            self._frames = data_bytes // BYTES_PER_FRAME
            descriptor, self._descriptor = self._descriptor, None
            os.close(descriptor)
        return self._frames

    def _sync_if_due(self) -> None:
        started = self._now()
        if started - self._synced_at < self._flush_s:
            return
        try:
            self._fsync(self._descriptor)
        except OSError as error:
            raise UnsyncedError(error.errno, error.strerror, str(self._path)) from error
        self._synced_at = started

    def _write_all(self, content: bytes) -> None:
        rest = memoryview(content)
        while rest:
            written = self._write(self._descriptor, rest)
            if written <= 0:
                raise OSError(errno.EIO, "nothing was written", str(self._path))
            rest = rest[written:]


def _check_segment(path: Path) -> tuple[int, bool]:
    """A segment's bytes of whole frames, and whether the file already says so.

    Raises ValueError if the header is not the writer's. Only reads.
    """
    with path.open("rb") as file:
        header = file.read(HEADER.size)
        size = os.fstat(file.fileno()).st_size
    own = _fixed_fields(_header(0))
    if len(header) != HEADER.size or _fixed_fields(header) != own:
        raise ValueError(f"{path}: not a segment written by Spool")
    data_bytes = _whole_frame_bytes(size)
    if data_bytes > MAX_DATA_BYTES:
        raise ValueError(f"{path}: too large for a WAV segment")
    consistent = size == HEADER.size + data_bytes and header == _header(data_bytes)
    return data_bytes, consistent


def recover_wav(path: Path, fsync: Callable[[int], object] = os.fsync) -> int:
    """Finish an unfinished segment after a crash and return its frames.

    Only for segments that were never closed successfully: all that follows the
    header is taken to be audio. A consistent file is synced but not written to.
    Raises ValueError, leaving the file alone, if the header is not the writer's.
    """
    data_bytes, consistent = _check_segment(path)
    descriptor = os.open(path, os.O_RDONLY if consistent else os.O_RDWR)
    try:
        if not consistent:
            _make_consistent(descriptor)
        # Even if nothing changed: an earlier sync may have failed.
        fsync(descriptor)
    finally:
        os.close(descriptor)
    return data_bytes // BYTES_PER_FRAME
