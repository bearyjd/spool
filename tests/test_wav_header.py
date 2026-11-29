"""WAV headers that disagree with the file: captures cut short, extra chunks."""

import json
import struct

import pytest
from synth import programme, quiet, write_wav

from spool.envelope import UnreadableAudioError, iter_blocks
from spool.sides import detect_sides, main

RATE = 8000
BYTES_PER_SECOND = RATE * 4


def claim_data_size(path, size):
    """Overwrite the length the header gives for the audio."""
    content = bytearray(path.read_bytes())
    at = content.index(b"data") + 4
    content[at : at + 4] = struct.pack("<I", size)
    path.write_bytes(bytes(content))
    return path


def chunk(name, body):
    return name + struct.pack("<I", len(body)) + body + b"\0" * (len(body) % 2)


def append(path, tail):
    content = path.read_bytes() + tail
    path.write_bytes(content[:4] + struct.pack("<I", len(content) - 8) + content[8:])
    return path


def report(capsys, path):
    assert main([str(path), "--json"]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("claimed_seconds", [0, 30])
def test_stale_header_does_not_truncate_the_analysis(tmp_path, capsys, claimed_seconds):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(42)])
    claim_data_size(path, claimed_seconds * BYTES_PER_SECOND)

    payload = report(capsys, path)

    assert payload["analysed_seconds"] == 90
    assert len(payload["candidates"]) == 1
    assert any("header" in warning for warning in payload["warnings"])


def test_analysed_duration_is_printed(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [programme(90)])

    assert main([str(path)]) == 0
    assert "Analysed 0:01:30.00" in capsys.readouterr().out


@pytest.mark.parametrize(
    "tail",
    [
        chunk(b"LIST", b"INFOISFT\x06\0\0\0tool\0\0"),
        chunk(b"junk", b"ABCDEFGH" * 60_000),
        chunk(b"LIST", b"INFO") + chunk(b"id3 ", b"x" * 40_001),
        chunk(b"junk", b"y" * 40_001)[:-1],  # last pad byte left out
        b"\x01\x02\x03",
    ],
    ids=["list", "large", "two", "unpadded", "stray-bytes"],
)
def test_trailing_chunks_are_not_audio(tmp_path, capsys, tail):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(10)])
    append(path, tail)

    payload = report(capsys, path)

    assert payload["analysed_seconds"] == 50
    assert payload["candidates"] == []
    assert payload["warnings"] == []


def test_playlist_named_wav_does_not_open_another_file(tmp_path):
    write_wav(tmp_path / "other.wav", [programme(2)])
    path = tmp_path / "list.wav"
    path.write_text("ffconcat version 1.0\nfile other.wav\n")

    with pytest.raises(UnreadableAudioError):
        list(iter_blocks(path))


@pytest.mark.parametrize(
    "content",
    [b"", b"RIFF", b"RIFF\x04\0\0\0WAVE", b"RIFF\xff\0\0\0WAVEfmt \xff\xff\0\0ab"],
)
def test_broken_headers_are_reported_cleanly(tmp_path, content):
    path = tmp_path / "broken.wav"
    path.write_bytes(content)

    with pytest.raises(UnreadableAudioError):
        detect_sides(path)


def test_file_without_read_permission_is_reported(tmp_path):
    path = write_wav(tmp_path / "a.wav", [programme(1)])
    path.chmod(0)

    with pytest.raises(UnreadableAudioError, match="a.wav"):
        detect_sides(path)


def test_stale_header_is_found_when_later_audio_looks_like_a_chunk_name(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [programme(1)])
    # Every sample is 0x4141, so the bytes read as the chunk name "AAAA".
    path.write_bytes(path.read_bytes() + b"A" * 4 * BYTES_PER_SECOND)

    assert report(capsys, path)["analysed_seconds"] == 5
