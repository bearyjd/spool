"""Import and headers that mislead: unstated rates, and what may follow the audio."""

import wave
from types import SimpleNamespace

import pytest
from takes import make_tape
from test_importer import FRAMES, entries, wav_bytes
from test_trailing_bytes import TAG_BLOCK
from test_wav_header import (
    BLOCK_ALIGN_FIELD,
    BYTE_RATE_FIELD,
    SAMPLE_RATE_FIELD,
    chunk,
    claim_data_size,
    zero_fields,
)

from spool import importer
from spool.importer import ImportRefused, import_take
from spool.limits import BYTES_PER_FRAME

HIDDEN = bytes(range(1, 101))
UNSTATED = {
    "byte-rate": (BYTE_RATE_FIELD,),
    "byte-rate-and-block-align": (BYTE_RATE_FIELD, BLOCK_ALIGN_FIELD),
}


@pytest.fixture(autouse=True)
def free_space(monkeypatch):
    """Plenty of room, whatever the machine running the tests has left."""
    space = SimpleNamespace(free=2**50)
    monkeypatch.setattr(importer.shutil, "disk_usage", lambda path: space)


@pytest.fixture
def tape(tmp_path):
    return make_tape(tmp_path / "tapes", "001")


@pytest.fixture
def source(tmp_path):
    return tmp_path / "source.wav"


def assert_imported(tape, source):
    content = source.read_bytes()

    record, added = import_take(tape, [source], ())

    copy = tape / "takes" / f"{record.number:02d}" / "seg-001.wav"
    assert added
    assert record.segments[0].frames == FRAMES
    assert copy.read_bytes() == source.read_bytes() == content


def assert_refused_as_stale(tape, source):
    content = source.read_bytes()

    with pytest.raises(ImportRefused, match=r"source\.wav: its header declares"):
        import_take(tape, [source], ())

    assert entries(tape) == []
    assert source.read_bytes() == content


@pytest.mark.parametrize("zeroed", UNSTATED.values(), ids=UNSTATED.keys())
def test_wave_reads_only_the_claim_whatever_rate_and_block_align_say(source, zeroed):
    # So the reader itself never reveals the bytes after the claimed audio.
    source.write_bytes(wav_bytes() + HIDDEN)
    zero_fields(source, *zeroed)

    with source.open("rb") as file, wave.open(file, "rb") as audio:
        assert audio.getnframes() == FRAMES
        assert len(audio.readframes(2 * FRAMES)) == FRAMES * BYTES_PER_FRAME


@pytest.mark.parametrize("claimed_frames", [0, FRAMES])
@pytest.mark.parametrize("zeroed", UNSTATED.values(), ids=UNSTATED.keys())
def test_hidden_audio_is_refused_when_no_byte_rate_is_stated(
    tape, source, zeroed, claimed_frames
):
    source.write_bytes(wav_bytes() + HIDDEN)
    claim_data_size(source, claimed_frames * BYTES_PER_FRAME)
    zero_fields(source, *zeroed)

    assert_refused_as_stale(tape, source)


@pytest.mark.parametrize("zeroed", UNSTATED.values(), ids=UNSTATED.keys())
def test_a_whole_file_stating_no_byte_rate_is_imported(tape, source, zeroed):
    source.write_bytes(wav_bytes())
    zero_fields(source, *zeroed)

    assert_imported(tape, source)


def test_a_whole_file_understating_its_byte_rate_is_imported(tape, source):
    content = bytearray(wav_bytes())
    offset, size = BYTE_RATE_FIELD
    content[offset : offset + size] = (1000).to_bytes(size, "little")
    source.write_bytes(bytes(content))

    assert_imported(tape, source)


def test_a_file_stating_no_sample_rate_is_refused(tape, source):
    source.write_bytes(wav_bytes())
    zero_fields(source, SAMPLE_RATE_FIELD, BYTE_RATE_FIELD)

    with pytest.raises(ImportRefused, match=r"source\.wav: 0 Hz"):
        import_take(tape, [source], ())

    assert entries(tape) == []


@pytest.mark.parametrize(
    "tail",
    [
        bytes(100) + TAG_BLOCK,
        chunk(b"LIST", b"INFO") + bytes(100),
        chunk(b"LIST", b"INFO") + chunk(b"junk", b"odd") + bytes(100),
        chunk(b"LIST", b"INFO") + bytes(100) + TAG_BLOCK,
        bytes(4096) + TAG_BLOCK,
    ],
    ids=["zeros-tag", "chunk-zeros", "chunks-zeros", "chunk-zeros-tag", "4096-tag"],
)
def test_a_tail_that_is_not_audio_is_imported(tape, source, tail):
    source.write_bytes(wav_bytes() + tail)

    assert_imported(tape, source)


def test_one_zero_more_than_the_padding_limit_before_a_tag_is_refused(tape, source):
    source.write_bytes(wav_bytes() + bytes(4097) + TAG_BLOCK)

    assert_refused_as_stale(tape, source)


@pytest.mark.parametrize(
    "tail",
    [TAG_BLOCK, bytes(100), bytes(4096), bytes(100) + TAG_BLOCK],
    ids=["tag", "zeros", "4096-zeros", "zeros-tag"],
)
def test_a_header_claiming_no_audio_is_refused_before_a_tag_or_zeros(
    tape, source, tail
):
    source.write_bytes(wav_bytes(frames=0) + tail)

    assert_refused_as_stale(tape, source)


@pytest.mark.parametrize(
    "tail, found",
    [
        (wav_bytes(seed=7), "RIFF"),  # cat a.wav b.wav
        (wav_bytes(seed=7)[:-400], "RIFF"),
        (b"RF64\xff\xff\xff\xffWAVE" + HIDDEN, "RF64"),
        (chunk(b"data", HIDDEN), "data"),
        (chunk(b"junk", b"odd") + chunk(b"data", HIDDEN), "data"),
        (chunk(b"junk", b"odd")[:-1] + chunk(b"data", HIDDEN), "data"),
        (chunk(b"LIST", b"INFO") + wav_bytes(seed=7) + TAG_BLOCK, "RIFF"),
    ],
    ids=[
        "appended-wav",
        "appended-cut-wav",
        "appended-rf64",
        "second-data",
        "odd-chunk-data",
        "unpadded-chunk-data",
        "chunk-wav-tag",
    ],
)
def test_a_file_with_more_audio_after_the_first_stretch_is_refused(
    tape, source, tail, found
):
    source.write_bytes(wav_bytes() + tail)
    content = source.read_bytes()

    with pytest.raises(ImportRefused, match=rf"source\.wav: a '{found}' chunk"):
        import_take(tape, [source], ())

    assert entries(tape) == []
    assert source.read_bytes() == content


def test_metadata_chunks_of_odd_length_are_imported(tape, source):
    names = (b"LIST", b"id3 ", b"bext", b"JUNK")
    tail = b"".join(chunk(name, b"data RIFF RF64.") for name in names)
    source.write_bytes(wav_bytes() + tail + TAG_BLOCK)

    assert_imported(tape, source)
