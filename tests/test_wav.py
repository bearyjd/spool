"""The segment writer: what is on disk after a close, a crash or a full disk."""

import errno
import os
import stat
import wave

import pytest

from spool.limits import BYTES_PER_FRAME, CHANNELS, RATE
from spool.wav import UnsyncedError, WavWriter, find_stale_header, recover_wav

HEADER_BYTES = 44
FLUSH_S = 2.0
BLOCK_S = 0.25
BLOCK_FRAMES = int(RATE * BLOCK_S)


class Clock:
    def __init__(self):
        self.time = 100.0

    def __call__(self):
        return self.time


class FsyncSpy:
    """Record what each sync covered, and fail the ones asked to."""

    def __init__(self):
        self.calls = []  # (is a folder, size)
        self.fail_on = None  # "file" or "folder": the next such sync raises once

    def __call__(self, descriptor):
        state = os.fstat(descriptor)
        kind = "folder" if stat.S_ISDIR(state.st_mode) else "file"
        if kind == self.fail_on:
            self.fail_on = None
            raise OSError(errno.ENOSPC, "No space left on device")
        os.fsync(descriptor)
        self.calls.append((kind == "folder", state.st_size))


def pcm(frames, start=0):
    """Bytes that differ from place to place, so a shift or a loss shows."""
    first, last = start * BYTES_PER_FRAME, (start + frames) * BYTES_PER_FRAME
    return bytes(index % 251 for index in range(first, last))


def read_back(path):
    with wave.open(str(path), "rb") as file:
        assert file.getframerate() == RATE
        assert file.getnchannels() == CHANNELS
        assert file.getsampwidth() == 2
        return file.readframes(file.getnframes())


def writer_at(path, **kwargs):
    return WavWriter(path, kwargs.pop("now", Clock()), FLUSH_S, **kwargs)


def unfinished(path, frames):
    """A segment as a killed process leaves it."""
    writer_at(path).append(pcm(frames))
    return path


def test_closed_file_reads_back_exactly(tmp_path):
    path = tmp_path / "a.wav"
    writer = writer_at(path)
    writer.append(pcm(1000))
    writer.append(pcm(500, start=1000))

    assert writer.frames == 1500
    assert writer.close() == 1500
    assert writer.frames == 1500
    assert read_back(path) == pcm(1500)
    assert path.stat().st_size == HEADER_BYTES + 1500 * BYTES_PER_FRAME
    assert find_stale_header(path) is None


def test_closing_again_changes_nothing(tmp_path):
    spy = FsyncSpy()
    writer = writer_at(tmp_path / "a.wav", fsync=spy)
    writer.append(pcm(10))
    writer.close()
    synced = len(spy.calls)

    assert writer.close() == 10
    assert len(spy.calls) == synced


def test_close_syncs_the_file_then_the_folder(tmp_path):
    spy = FsyncSpy()
    writer = writer_at(tmp_path / "a.wav", fsync=spy)
    writer.append(pcm(10))
    spy.calls.clear()

    writer.close()

    assert [folder for folder, _ in spy.calls] == [False, True]
    assert spy.calls[0][1] == HEADER_BYTES + 10 * BYTES_PER_FRAME


def test_closed_writer_takes_no_more_audio(tmp_path):
    path = tmp_path / "a.wav"
    writer = writer_at(path)
    writer.close()

    with pytest.raises(ValueError, match="no more audio"):
        writer.append(pcm(1))
    assert read_back(path) == b""


def test_partial_frames_are_refused_and_nothing_is_written(tmp_path):
    path = tmp_path / "a.wav"
    writer = writer_at(path)

    with pytest.raises(ValueError, match="whole frames"):
        writer.append(b"\0" * 3)

    assert path.stat().st_size == HEADER_BYTES
    writer.append(pcm(2))
    assert writer.close() == 2


def test_refuses_to_overwrite(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"an earlier take")

    with pytest.raises(FileExistsError):
        writer_at(path)

    assert path.read_bytes() == b"an earlier take"


def test_creation_is_durable_before_first_append(tmp_path):
    spy = FsyncSpy()

    writer_at(tmp_path / "a.wav", fsync=spy)

    assert [folder for folder, _ in spy.calls] == [False, True]
    assert spy.calls[0][1] == HEADER_BYTES


@pytest.mark.parametrize("failing", ["write", "file", "folder"])
def test_failed_creation_leaves_no_file(tmp_path, failing):
    path = tmp_path / "a.wav"
    spy = FsyncSpy()
    spy.fail_on = failing

    def full(descriptor, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    write = full if failing == "write" else os.write

    with pytest.raises(OSError, match="No space left"):
        writer_at(path, fsync=spy, write=write)

    assert not path.exists()


def test_flushes_at_interval(tmp_path):
    clock, spy = Clock(), FsyncSpy()
    writer = writer_at(tmp_path / "a.wav", now=clock, fsync=spy)
    spy.calls.clear()
    flushed_at = []

    for _ in range(20):
        clock.time += BLOCK_S
        before = len(spy.calls)
        writer.append(pcm(100))
        if len(spy.calls) > before:
            flushed_at.append(clock.time - 100.0)

    assert flushed_at == [2.0, 4.0]
    assert [folder for folder, _ in spy.calls] == [False, False]


def test_failed_flush_is_reported_and_tried_again(tmp_path):
    clock, spy = Clock(), FsyncSpy()
    path = tmp_path / "a.wav"
    writer = writer_at(path, now=clock, fsync=spy)
    clock.time += FLUSH_S
    spy.fail_on = "file"

    with pytest.raises(UnsyncedError, match="No space left") as raised:
        writer.append(pcm(10))

    assert raised.value.errno == errno.ENOSPC
    assert raised.value.filename == str(path)
    assert writer.frames == 10  # all of it is in the file: not to be appended again
    spy.calls.clear()
    writer.append(pcm(10, start=10))
    assert len(spy.calls) == 1
    assert writer.close() == 20
    assert read_back(path) == pcm(20)


def test_unclosed_file_recovers_all_written_frames(tmp_path):
    path = unfinished(tmp_path / "a.wav", 3000)

    assert recover_wav(path) == 3000
    assert read_back(path) == pcm(3000)


def test_unfinished_segment_holding_audio_has_a_stale_header(tmp_path):
    path = unfinished(tmp_path / "a.wav", RATE)

    stale = find_stale_header(path)

    assert stale is not None
    assert (stale.claimed_seconds, stale.held_seconds) == (0.0, 1.0)


def test_power_cut_loses_at_most_bound(tmp_path):
    clock, spy = Clock(), FsyncSpy()
    path = tmp_path / "a.wav"
    writer = writer_at(path, now=clock, fsync=spy)
    block = pcm(BLOCK_FRAMES)
    blocks = int(12 / BLOCK_S)
    for _ in range(blocks):
        writer.append(block)
        clock.time += BLOCK_S  # so the 12 s end well after the last flush
    synced = [size for folder, size in spy.calls if not folder]

    os.truncate(path, synced[-1])

    lost_s = blocks * BLOCK_S - recover_wav(path) / RATE
    assert 0 < lost_s <= 5.0


def test_recover_drops_partial_frame(tmp_path):
    path = unfinished(tmp_path / "a.wav", 100)
    os.truncate(path, path.stat().st_size - 3)

    assert recover_wav(path) == 99
    assert read_back(path) == pcm(99)
    assert path.stat().st_size == HEADER_BYTES + 99 * BYTES_PER_FRAME


def test_recover_corrects_a_header_claiming_more_than_the_file_holds(tmp_path):
    path = tmp_path / "a.wav"
    writer = writer_at(path)
    writer.append(pcm(100))
    writer.close()
    os.truncate(path, HEADER_BYTES + 40 * BYTES_PER_FRAME)

    assert recover_wav(path) == 40
    assert read_back(path) == pcm(40)


def test_recover_syncs_what_it_patched(tmp_path):
    path = unfinished(tmp_path / "a.wav", 100)
    spy = FsyncSpy()

    recover_wav(path, fsync=spy)

    assert spy.calls == [(False, HEADER_BYTES + 100 * BYTES_PER_FRAME)]


@pytest.mark.parametrize("frames", [0, 100])
def test_recover_writes_nothing_to_a_consistent_file(tmp_path, monkeypatch, frames):
    path = tmp_path / "a.wav"
    writer = writer_at(path)
    writer.append(pcm(frames))
    writer.close()
    os.utime(path, ns=(1, 1))
    content = path.read_bytes()

    def forbidden(*_args):
        raise AssertionError("a consistent file was written to")

    monkeypatch.setattr(os, "pwrite", forbidden)
    monkeypatch.setattr(os, "ftruncate", forbidden)

    assert recover_wav(path) == frames
    assert path.read_bytes() == content
    assert path.stat().st_mtime_ns == 1


def test_recover_retried_after_a_failed_sync_syncs_again(tmp_path):
    path = unfinished(tmp_path / "a.wav", 100)
    spy = FsyncSpy()
    spy.fail_on = "file"
    with pytest.raises(OSError, match="No space left"):
        recover_wav(path, fsync=spy)

    assert recover_wav(path, fsync=spy) == 100
    assert len(spy.calls) == 1


def other_wav(path):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(CHANNELS)
        file.setsampwidth(2)
        file.setframerate(44_100)
        file.writeframes(pcm(10))
    return path.read_bytes()


def own_header(path):
    writer_at(path).close()
    content = path.read_bytes()
    path.unlink()
    return content


@pytest.mark.parametrize(
    "damage",
    [
        lambda header: b"",
        lambda header: header[:HEADER_BYTES - 1],
        lambda header: b"RIFX" + header[4:] + pcm(4),
        lambda header: header[:36] + b"LIST" + header[40:] + pcm(4),
        lambda header: pcm(40),
    ],
    ids=["empty", "cut-short", "magic", "chunk", "not-wav"],
)
def test_recover_rejects_other_layouts_and_leaves_them(tmp_path, damage):
    path = tmp_path / "a.wav"
    content = damage(own_header(path))
    path.write_bytes(content)

    with pytest.raises(ValueError, match=r"a\.wav"):
        recover_wav(path)

    assert path.read_bytes() == content


def test_recover_rejects_another_sample_rate(tmp_path):
    path = tmp_path / "a.wav"
    content = other_wav(path)

    with pytest.raises(ValueError, match=r"a\.wav"):
        recover_wav(path)

    assert path.read_bytes() == content


def test_recover_reports_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        recover_wav(tmp_path / "a.wav")

    assert not (tmp_path / "a.wav").exists()


def filling_disk(space):
    """A ``write`` that takes at most 1001 bytes at a time until ``space`` is used."""
    left = [HEADER_BYTES + space]

    def write(descriptor, data):
        if not left[0]:
            raise OSError(errno.ENOSPC, "No space left on device")
        written = os.write(descriptor, data[: min(1001, left[0])])
        left[0] -= written
        return written

    return write


def test_short_write_is_completed_and_enospc_propagates(tmp_path):
    path = tmp_path / "a.wav"
    writer = writer_at(path, write=filling_disk(6002))
    writer.append(pcm(1000))  # 4000 bytes, in several short writes

    with pytest.raises(OSError, match="No space left") as raised:
        writer.append(pcm(1000, start=1000))

    assert raised.value.errno == errno.ENOSPC
    assert not isinstance(raised.value, UnsyncedError)
    assert writer.frames == 1500  # 2002 more bytes fitted: 500 frames and a half
    assert writer.close() == 1500
    assert read_back(path) == pcm(1500)


def test_nothing_is_appended_after_a_failed_append(tmp_path):
    path = tmp_path / "a.wav"
    writer = writer_at(path, write=filling_disk(6))
    with pytest.raises(OSError, match="No space left"):
        writer.append(pcm(10))

    # More audio after half a frame would shift every later sample.
    with pytest.raises(ValueError, match="no more audio"):
        writer.append(pcm(1))

    assert writer.close() == 1


def test_a_write_that_makes_no_progress_is_an_error(tmp_path):
    calls = []

    def stuck(descriptor, data):
        calls.append(len(data))
        return os.write(descriptor, data) if len(calls) == 1 else 0

    writer = writer_at(tmp_path / "a.wav", write=stuck)

    with pytest.raises(OSError, match="nothing was written") as raised:
        writer.append(pcm(1))
    assert not isinstance(raised.value, UnsyncedError)
    assert len(calls) == 2


@pytest.mark.parametrize("failing", ["file", "folder"])
def test_close_can_be_repeated_after_it_failed(tmp_path, failing):
    path = tmp_path / "a.wav"
    spy = FsyncSpy()
    writer = writer_at(path, fsync=spy)
    writer.append(pcm(100))
    spy.fail_on = failing

    with pytest.raises(OSError, match="No space left"):
        writer.close()
    with pytest.raises(ValueError, match="no more audio"):
        writer.append(pcm(1))
    spy.calls.clear()

    assert writer.close() == 100
    assert [folder for folder, _ in spy.calls] == [False, True]
    assert read_back(path) == pcm(100)


def test_close_can_be_repeated_after_the_header_could_not_be_written(
    tmp_path, monkeypatch
):
    path = tmp_path / "a.wav"
    writer = writer_at(path)
    writer.append(pcm(100))

    with monkeypatch.context() as patch:
        patch.setattr(os, "pwrite", lambda *_args: 7)
        with pytest.raises(OSError, match="header"):
            writer.close()

    assert writer.close() == 100
    assert read_back(path) == pcm(100)


def test_audio_beyond_what_a_wav_can_describe_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("spool.wav.MAX_DATA_BYTES", 10 * BYTES_PER_FRAME)
    path = tmp_path / "a.wav"
    writer = writer_at(path)
    writer.append(pcm(10))

    with pytest.raises(OSError, match="too large") as raised:
        writer.append(pcm(1, start=10))

    assert raised.value.errno == errno.EFBIG
    assert not isinstance(raised.value, UnsyncedError)
    # Like every append that did not take all its audio, it ends the segment.
    with pytest.raises(ValueError, match="no more audio"):
        writer.append(b"")
    assert writer.close() == 10
    assert read_back(path) == pcm(10)


def test_recover_rejects_more_audio_than_a_wav_can_describe(tmp_path, monkeypatch):
    path = unfinished(tmp_path / "a.wav", 11)
    content = path.read_bytes()
    monkeypatch.setattr("spool.wav.MAX_DATA_BYTES", 10 * BYTES_PER_FRAME)

    with pytest.raises(ValueError, match="too large"):
        recover_wav(path)

    assert path.read_bytes() == content


def test_recover_rejects_a_read_only_file_of_another_layout(tmp_path):
    path = tmp_path / "a.wav"
    content = other_wav(path)
    path.chmod(0o444)

    with pytest.raises(ValueError, match=r"a\.wav"):
        recover_wav(path)

    assert path.read_bytes() == content


def test_recover_accepts_a_consistent_read_only_file(tmp_path):
    path = tmp_path / "a.wav"
    writer = writer_at(path)
    writer.append(pcm(10))
    writer.close()
    path.chmod(0o444)

    assert recover_wav(path) == 10
