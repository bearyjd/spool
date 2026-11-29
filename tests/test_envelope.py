import signal
import subprocess
from pathlib import Path

import pytest
from synth import Seg, programme, write_wav

from spool import envelope
from spool.envelope import (
    FLOOR_DB,
    Block,
    MissingFfmpegError,
    MissingFileError,
    UnreadableAudioError,
    iter_blocks,
    parse_blocks,
)


def _frame(index: int, **levels: str) -> list[str]:
    lines = [f"frame:{index}    pts:{index * 12000}   pts_time:{index * 0.25}\n"]
    for key, value in levels.items():
        channel, name = key.split("_", 1)
        lines.append(f"lavfi.astats.{channel[1:]}.{name}={value}\n")
    return lines


def test_parse_reads_both_channels_per_block():
    lines = _frame(0, c1_Peak_level="-20", c1_RMS_level="-25", c2_Peak_level="-30", c2_RMS_level="-35")
    lines += _frame(1, c1_Peak_level="-1", c1_RMS_level="-2", c2_Peak_level="-3", c2_RMS_level="-4")

    assert list(parse_blocks(lines)) == [Block(-25, -35, -20, -30), Block(-2, -4, -1, -3)]


def test_parse_clamps_infinite_and_nan_levels_to_the_floor():
    lines = _frame(0, c1_Peak_level="-inf", c1_RMS_level="-inf", c2_Peak_level="nan", c2_RMS_level="-nan")

    assert list(parse_blocks(lines)) == [Block(FLOOR_DB, FLOOR_DB, FLOOR_DB, FLOOR_DB)]


def test_parse_mirrors_a_mono_channel():
    lines = _frame(0, c1_Peak_level="-10", c1_RMS_level="-15")

    assert list(parse_blocks(lines)) == [Block(-15, -15, -10, -10)]


def test_parse_of_no_output_yields_nothing():
    assert list(parse_blocks([])) == []


def test_parse_ignores_unrelated_lines():
    lines = ["something else\n", *_frame(0, c1_Peak_level="-10", c1_RMS_level="-15"), "lavfi.other=1\n"]

    assert len(list(parse_blocks(lines))) == 1


def test_parse_rejects_a_malformed_level():
    with pytest.raises(UnreadableAudioError):
        list(parse_blocks(_frame(0, c1_RMS_level="oops")))


def test_parse_rejects_a_block_without_a_level():
    with pytest.raises(UnreadableAudioError, match="no level"):
        list(parse_blocks(_frame(0, c1_Peak_level="-10")))


@pytest.mark.parametrize("rate", [8000, 48000])
def test_iter_blocks_measures_quarter_second_levels(tmp_path, rate):
    path = write_wav(tmp_path / "a.wav", [programme(1, -20, -30), Seg(1, -60)], rate=rate)

    result = list(iter_blocks(path))

    assert len(result) == 8
    assert result[1].rms_left == pytest.approx(-20, abs=1.0)
    assert result[1].rms_right == pytest.approx(-30, abs=1.0)
    assert result[6].rms_left == pytest.approx(-60, abs=1.5)
    assert result[1].peak_left > result[1].rms_left


def test_iter_blocks_accepts_a_name_that_looks_like_a_protocol(tmp_path, monkeypatch):
    write_wav(tmp_path / "http:side.wav", [programme(1)])
    # Only a relative name could be mistaken for a protocol.
    monkeypatch.chdir(tmp_path)

    assert len(list(iter_blocks(Path("http:side.wav")))) == 4


def test_abandoning_the_stream_kills_ffmpeg(tmp_path, monkeypatch):
    # Long enough that ffmpeg is still blocked on its output pipe when we stop.
    path = write_wav(tmp_path / "a.wav", [programme(300)])
    started = []

    class Recorded(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(envelope.subprocess, "Popen", Recorded)
    stream = iter_blocks(path)

    assert next(stream).rms_left < 0
    stream.close()

    assert [process.returncode for process in started] == [-signal.SIGKILL]


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(MissingFileError, match="nope.wav"):
        list(iter_blocks(tmp_path / "nope.wav"))


def test_missing_ffmpeg_is_reported(tmp_path, monkeypatch):
    path = write_wav(tmp_path / "a.wav", [programme(1)])
    monkeypatch.setattr(envelope, "FFMPEG", "ffmpeg-that-does-not-exist")

    with pytest.raises(MissingFfmpegError, match="ffmpeg"):
        list(iter_blocks(path))


def test_unreadable_file_is_reported(tmp_path):
    path = tmp_path / "junk.wav"
    path.write_bytes(b"this is not audio" * 100)

    with pytest.raises(UnreadableAudioError, match="junk.wav"):
        list(iter_blocks(path))


def test_wav_without_samples_is_reported(tmp_path):
    path = write_wav(tmp_path / "empty.wav", [])

    with pytest.raises(UnreadableAudioError, match="no audio"):
        list(iter_blocks(path))
