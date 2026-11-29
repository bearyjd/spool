"""Bytes after the claimed audio: padding, tags, or something that may be audio."""

import random

import pytest
from synth import programme, quiet, write_wav
from test_wav_header import BYTES_PER_SECOND, append, chunk, claim_data_size, report

from spool.sides import analyse, main
from spool.wav import StaleHeader, find_header_problem, find_stale_header

MARK = "+0.00 depends on bytes after the claimed audio, which may not be audio"
NOISE = random.Random(3).randbytes(20 * BYTES_PER_SECOND)
TAG_BLOCK = b"TAG" + b"synthetic title".ljust(125, b"\0")


def doubt(byte_count):
    return (
        f"{byte_count} bytes after the claimed audio are not whole chunks; "
        "analysed as audio and may not be audio"
    )


def ending_in_quiet(tmp_path):
    """Alone this gives no candidate: its quiet stretch touches the end."""
    return write_wav(tmp_path / "a.wav", [programme(40), quiet(10)])


@pytest.mark.parametrize(
    "tail",
    [
        b"\0" * 12 + chunk(b"LIST", NOISE),
        b"LIST" + (len(NOISE) + 1000).to_bytes(4, "little") + NOISE,
        b"ID3\x04\0\0\0\0\0\0" + NOISE,
    ],
    ids=["zeros-then-chunk", "overrunning-chunk", "raw-id3"],
)
def test_other_trailing_bytes_are_analysed_but_doubted(tmp_path, capsys, tail):
    path = append(ending_in_quiet(tmp_path), tail)

    payload = report(capsys, path)

    assert payload["analysed_seconds"] > 69
    # ffmpeg adds its own warning if the file ends in the middle of a frame.
    assert payload["warnings"][0] == (
        f"the WAV header claims 50.00 s of audio; {doubt(len(tail))}"
    )
    (candidate,) = payload["candidates"]
    assert candidate["depends_on_unclaimed_bytes"] is True
    assert candidate["reasons"][-1] == MARK


def test_the_mark_is_shown_in_the_text_report(tmp_path, capsys):
    path = append(ending_in_quiet(tmp_path), b"ID3\x04\0\0\0\0\0\0" + NOISE)

    assert main([str(path)]) == 0

    captured = capsys.readouterr()
    assert f"- {MARK}" in captured.out
    assert "may not be audio" in captured.err


@pytest.mark.parametrize(
    "tail",
    [
        b"\0" * 8,
        b"\0" * 16,
        b"\0" * 4096,
        TAG_BLOCK,
        b"\0" * 512 + TAG_BLOCK,
        chunk(b"LIST", b"INFO") + b"\0" * 100,
        chunk(b"LIST", b"INFO") + TAG_BLOCK,
    ],
    ids=["8", "16", "4096", "tag", "zeros-tag", "chunk-zeros", "chunk-tag"],
)
def test_short_zero_padding_and_a_final_tag_are_not_audio(tmp_path, capsys, tail):
    path = append(ending_in_quiet(tmp_path), tail)

    payload = report(capsys, path)

    assert find_header_problem(path) is None
    assert payload["analysed_seconds"] == 50
    assert payload["warnings"] == []
    assert payload["candidates"] == []


@pytest.mark.parametrize(
    "tail",
    [
        b"\0" * 4097,
        b"\0" * 20 * BYTES_PER_SECOND,
        b"\0" * 100 + NOISE,
        TAG_BLOCK + b"\x01" * 8,
        b"\x01" * 8 + TAG_BLOCK,
        b"TAG" + b"\x01" * 200,
    ],
    ids=[
        "long-zeros",
        "20s-zeros",
        "zeros-noise",
        "tag-not-final",
        "bytes-before-tag",
        "oversized-tag",
    ],
)
def test_more_than_padding_or_a_tag_may_be_audio(tmp_path, tail):
    path = append(ending_in_quiet(tmp_path), tail)

    expected = StaleHeader(50.0, 50.0 + len(tail) / BYTES_PER_SECOND, len(tail))
    assert find_stale_header(path) == expected


@pytest.mark.parametrize(
    "audio", [b"\0" * 400, TAG_BLOCK], ids=["silence", "tag-like"]
)
def test_a_header_claiming_no_audio_has_no_padding(tmp_path, audio):
    path = claim_data_size(write_wav(tmp_path / "a.wav", []), 0)
    path.write_bytes(path.read_bytes() + audio)

    assert find_stale_header(path) is not None


def test_only_candidates_that_need_the_unclaimed_audio_are_marked(tmp_path, capsys):
    segments = [programme(40), quiet(8), programme(100), quiet(8), programme(40)]
    path = write_wav(tmp_path / "a.wav", segments)
    claim_data_size(path, 140 * BYTES_PER_SECOND)  # ends before the second gap

    payload = report(capsys, path)

    marks = {
        candidate["gap_start"]: candidate["depends_on_unclaimed_bytes"]
        for candidate in payload["candidates"]
    }
    assert payload["analysed_seconds"] == 196
    assert marks == {40: False, 148: True}
    for candidate in payload["candidates"]:
        assert (MARK in candidate["reasons"]) is candidate["depends_on_unclaimed_bytes"]


def test_a_candidate_the_unclaimed_audio_changes_is_marked(tmp_path, capsys):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(42)])
    claim_data_size(path, 52 * BYTES_PER_SECOND)  # 4 s of programme after the gap

    (candidate,) = report(capsys, path)["candidates"]

    assert candidate["depends_on_unclaimed_bytes"] is True


@pytest.mark.parametrize(("tape_minutes", "marked"), [(4, True), (None, False)])
def test_a_partner_gap_in_the_unclaimed_bytes_marks_the_candidate_it_supports(
    tmp_path, tape_minutes, marked
):
    # Gaps at 20 and 144 s are one 2 minute side apart; neither fits the start.
    segments = [programme(20), quiet(8), programme(116), quiet(8), programme(20)]
    path = write_wav(tmp_path / "a.wav", segments)
    claim_data_size(path, 100 * BYTES_PER_SECOND)  # past all the first gap needs

    found = {c.gap_start: c for c in analyse(path, tape_minutes).candidates}

    assert found[144].depends_on_unclaimed_bytes is True
    assert found[20].depends_on_unclaimed_bytes is marked
    assert (MARK in found[20].reasons) is marked
    if marked:
        assert found[20].timing_fit == 1.0
        assert "before the gap at 0:02:24.00" in found[20].reasons[-2]


@pytest.mark.parametrize("claimed_seconds", [90, 0xFFFFFFFF / BYTES_PER_SECOND])
def test_candidates_are_unmarked_without_unclaimed_bytes(
    tmp_path, capsys, claimed_seconds
):
    path = write_wav(tmp_path / "a.wav", [programme(40), quiet(8), programme(42)])
    claim_data_size(path, round(claimed_seconds * BYTES_PER_SECOND))

    (candidate,) = report(capsys, path)["candidates"]

    assert candidate["depends_on_unclaimed_bytes"] is False
    assert MARK not in candidate["reasons"]
