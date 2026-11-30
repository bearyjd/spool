import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from synth import programme, quiet, write_wav

from spool import envelope
from spool.sides import format_time, main

SOURCE = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def capture(tmp_path):
    return write_wav(tmp_path / "capture.wav", [programme(40), quiet(8), programme(40)])


def test_json_output(capture, capsys):
    assert main([str(capture), "--json", "--tape-minutes", "1.4"]) == 0

    payload = json.loads(capsys.readouterr().out)
    (candidate,) = payload["candidates"]
    assert candidate["gap_start"] == pytest.approx(40, abs=0.5)
    assert candidate["previous_side_end"] == candidate["gap_end"]
    assert candidate["next_side_start"] == candidate["gap_start"]
    assert isinstance(candidate["reasons"], list)


def test_text_output(capture, capsys):
    assert main([str(capture)]) == 0

    out = capsys.readouterr().out
    assert "0:00:40.00" in out
    assert "score" in out
    assert "previous side ends" in out


def test_text_output_without_candidates(tmp_path, capsys):
    path = write_wav(tmp_path / "plain.wav", [programme(40)])

    assert main([str(path)]) == 0
    assert "No side switch proposed" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0, "0:00:00.00"), (59.999, "0:01:00.00"), (1870.25, "0:31:10.25"), (3600, "1:00:00.00")],
)
def test_format_time(seconds, text):
    assert format_time(seconds) == text


def test_missing_file_message(tmp_path, capsys):
    assert main([str(tmp_path / "gone.wav")]) == 2

    err = capsys.readouterr().err
    assert "gone.wav" in err
    assert "Traceback" not in err


def test_missing_ffmpeg_message(capture, capsys, monkeypatch):
    monkeypatch.setattr(envelope, "FFMPEG", "ffmpeg-that-does-not-exist")

    assert main([str(capture)]) == 2
    assert "ffmpeg" in capsys.readouterr().err


def test_unreadable_audio_message(tmp_path, capsys):
    path = tmp_path / "junk.wav"
    path.write_bytes(b"junk")

    assert main([str(path)]) == 2
    assert "could not read" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan"])
def test_bad_tape_minutes_is_a_usage_error(capture, value):
    with pytest.raises(SystemExit) as exit_info:
        main([str(capture), "--tape-minutes", value])

    assert exit_info.value.code == 2


def test_runs_as_a_module_without_modifying_the_input(capture):
    before = capture.read_bytes()

    done = subprocess.run(
        [sys.executable, "-m", "spool.sides", str(capture), "--json"],
        env={
            "HOME": os.environ["HOME"],
            "PYTHONPATH": str(SOURCE),
            "PATH": os.environ["PATH"],
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    assert capture.read_bytes() == before
