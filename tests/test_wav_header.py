"""WAV headers that disagree with the file: captures cut short, extra chunks."""

import json
import struct

import pytest
from synth import programme, quiet, write_wav

from spool.envelope import UnreadableAudioError, iter_blocks
from spool.sides import detect_sides, main
from spool.wav import (
    OverclaimingHeader,
    StaleHeader,
    find_header_problem,
    find_stale_header,
)

RATE = 8000
BYTES_PER_SECOND = RATE * 4
HEADER_BYTES = 44  # what the wave module writes before the audio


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


def cut_to(path, seconds):
    """Cut the file on a frame boundary, leaving its header as it was."""
    path.write_bytes(path.read_bytes()[: HEADER_BYTES + int(seconds * BYTES_PER_SECOND)])
    return path


@pytest.mark.parametrize("held_seconds", [60, 45, 20])
def test_audio_shorter_than_the_header_claims_is_warned_about(
    tmp_path, capsys, held_seconds
):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(10), programme(40)])
    cut_to(path, held_seconds)

    assert main([str(path), "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert payload["analysed_seconds"] == held_seconds
    assert payload["warnings"] == [
        (
            f"the WAV header claims 90.00 s, file holds {held_seconds:.2f} s; "
            "the capture may be cut off or unfinalised"
        )
    ]
    assert "cut off or unfinalised" in captured.err


def test_over_claiming_header_is_distinct_from_a_stale_one(tmp_path):
    path = cut_to(write_wav(tmp_path / "a.wav", [programme(5)]), 2)

    assert find_header_problem(path) == OverclaimingHeader(5.0, 2.0)
    assert find_stale_header(path) is None  # nothing is hidden from a reader


def test_largest_data_size_on_a_whole_file_is_warned_about(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(42)])
    claim_data_size(path, 0xFFFFFFFF)

    payload = report(capsys, path)

    assert payload["analysed_seconds"] == 90
    assert len(payload["candidates"]) == 1
    assert any("cut off or unfinalised" in text for text in payload["warnings"])


def test_odd_sized_audio_without_its_pad_byte_is_sound(tmp_path):
    path = tmp_path / "odd.wav"
    fmt = struct.pack("<HHIIHH", 1, 1, RATE, RATE, 1, 8)  # 8-bit mono
    data = b"data" + struct.pack("<I", 3) + b"\x80" * 3
    content = b"WAVE" + chunk(b"fmt ", fmt) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(content)) + content)

    assert find_header_problem(path) is None


# Where the fields are in a header the wave module writes, and how long each is.
SAMPLE_RATE_FIELD = (24, 4)
BYTE_RATE_FIELD = (28, 4)
BLOCK_ALIGN_FIELD = (32, 2)


def zero_fields(path, *fields):
    """Overwrite header fields with zeros."""
    content = bytearray(path.read_bytes())
    for offset, size in fields:
        content[offset : offset + size] = bytes(size)
    path.write_bytes(bytes(content))
    return path


@pytest.mark.parametrize("claimed_seconds", [0, 52])
def test_stale_header_with_no_byte_rate_is_warned_about(
    tmp_path, capsys, claimed_seconds
):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(42)])
    claim_data_size(path, claimed_seconds * BYTES_PER_SECOND)
    zero_fields(path, BYTE_RATE_FIELD)
    unclaimed = (90 - claimed_seconds) * BYTES_PER_SECOND

    assert find_stale_header(path) == StaleHeader(claimed_seconds, 90, unclaimed)
    payload = report(capsys, path)

    assert payload["analysed_seconds"] == 90
    assert len(payload["candidates"]) == 1
    assert payload["warnings"] == [
        (
            f"the WAV header claims {claimed_seconds:.2f} s of audio; {unclaimed} "
            "bytes after the claimed audio are not whole chunks; analysed as audio "
            "and may not be audio"
        )
    ]


def test_over_claiming_header_with_no_byte_rate_is_found(tmp_path):
    path = cut_to(write_wav(tmp_path / "a.wav", [programme(5)]), 2)
    zero_fields(path, BYTE_RATE_FIELD)

    assert find_header_problem(path) == OverclaimingHeader(5.0, 2.0)


def test_whole_file_with_no_byte_rate_is_sound(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(10)])
    zero_fields(path, BYTE_RATE_FIELD)

    payload = report(capsys, path)

    assert find_header_problem(path) is None
    assert payload["analysed_seconds"] == 50
    assert payload["warnings"] == []


@pytest.mark.parametrize(
    "other", [BLOCK_ALIGN_FIELD, SAMPLE_RATE_FIELD], ids=["block-align", "sample-rate"]
)
def test_a_byte_rate_that_cannot_be_derived_leaves_the_header_unchecked(
    tmp_path, other
):
    path = write_wav(tmp_path / "a.wav", [programme(5)])
    claim_data_size(path, 2 * BYTES_PER_SECOND)
    zero_fields(path, BYTE_RATE_FIELD, other)

    assert find_header_problem(path) is None


@pytest.mark.parametrize(
    "claimed_seconds, held_seconds, analysed_seconds",
    [(30, 90, 30), (90, 90, 90), (90, 45, 45), (0, 90, 90)],
    ids=["understated", "whole", "cut-short", "claims-nothing"],
)
def test_no_byte_rate_or_block_align_is_warned_about(
    tmp_path, capsys, claimed_seconds, held_seconds, analysed_seconds
):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(10), programme(40)])
    claim_data_size(path, claimed_seconds * BYTES_PER_SECOND)
    cut_to(path, held_seconds)
    zero_fields(path, BYTE_RATE_FIELD, BLOCK_ALIGN_FIELD)

    assert main([str(path), "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert payload["analysed_seconds"] == analysed_seconds
    assert payload["warnings"] == [
        (
            "the WAV header gives no byte rate or block align; the audio length it "
            "claims cannot be checked, and audio may be left out of the analysis"
        )
    ]
    assert "cannot be checked" in captured.err


def test_a_stated_byte_rate_is_enough_to_check_a_header(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(10)])
    zero_fields(path, BLOCK_ALIGN_FIELD)

    assert report(capsys, path)["warnings"] == []


def state_byte_rate(path, byte_rate):
    """Overwrite the byte rate the header gives."""
    offset, size = BYTE_RATE_FIELD
    content = bytearray(path.read_bytes())
    content[offset : offset + size] = struct.pack("<I", byte_rate)
    path.write_bytes(bytes(content))
    return path


def test_understated_byte_rate_does_not_hide_a_dependence_on_unclaimed_bytes(
    tmp_path, capsys
):
    # The claimed 50 s alone give no candidate: the quiet touches their end.
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(10), programme(40)])
    claim_data_size(path, 50 * BYTES_PER_SECOND)
    state_byte_rate(path, BYTES_PER_SECOND // 2)

    payload = report(capsys, path)

    (candidate,) = payload["candidates"]
    assert candidate["depends_on_unclaimed_bytes"] is True
    assert payload["warnings"][0].startswith("the WAV header claims 50.00 s")


def stale_wav(path, format_tag, byte_rate, extension=b""):
    """2 s claimed of 5 s held, as 16-bit stereo with the given "fmt " chunk."""
    fmt = struct.pack("<HHIIHH", format_tag, 2, RATE, byte_rate, 4, 16) + extension
    claimed, held = 2 * BYTES_PER_SECOND, 5 * BYTES_PER_SECOND
    data = b"data" + struct.pack("<I", claimed) + b"\x01" * held
    content = b"WAVE" + chunk(b"fmt ", fmt) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(content)) + content)
    return path


def extensible(subformat):
    """What follows the 16 common bytes of an extensible "fmt " chunk."""
    guid_tail = bytes.fromhex("000000001000800000aa00389b71")
    guid = struct.pack("<H", subformat) + guid_tail
    return struct.pack("<HHI", 22, 16, 3) + guid


PCM, FLOAT, EXTENSIBLE = 1, 3, 0xFFFE


@pytest.mark.parametrize(
    "format_tag, extension",
    [(PCM, b""), (EXTENSIBLE, extensible(PCM))],
    ids=["pcm", "extensible-pcm"],
)
@pytest.mark.parametrize(
    "stated, rate_used",
    [
        (BYTES_PER_SECOND // 2, BYTES_PER_SECOND),
        (0, BYTES_PER_SECOND),
        (BYTES_PER_SECOND, BYTES_PER_SECOND),
        (BYTES_PER_SECOND * 2, BYTES_PER_SECOND * 2),
    ],
    ids=["low", "zero", "true", "high"],
)
def test_pcm_lengths_never_use_less_than_the_frame_layout_rate(
    tmp_path, format_tag, extension, stated, rate_used
):
    path = stale_wav(tmp_path / "a.wav", format_tag, stated, extension)
    claimed, held = 2 * BYTES_PER_SECOND, 5 * BYTES_PER_SECOND

    assert find_stale_header(path) == StaleHeader(
        claimed / rate_used, held / rate_used, held - claimed
    )


@pytest.mark.parametrize(
    "format_tag, extension",
    [
        (FLOAT, b""),
        (EXTENSIBLE, extensible(FLOAT)),
        (EXTENSIBLE, b""),  # too short to say what it holds
    ],
    ids=["float", "extensible-float", "short-extensible"],
)
def test_other_formats_keep_the_stated_byte_rate(tmp_path, format_tag, extension):
    stated = BYTES_PER_SECOND // 2
    path = stale_wav(tmp_path / "a.wav", format_tag, stated, extension)

    assert find_stale_header(path).claimed_seconds == 4
