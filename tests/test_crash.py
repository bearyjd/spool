"""A killed recorder and a power cut: what was recorded is found again."""

import os
import stat
import subprocess
import sys
import time
from pathlib import Path

from fakes import Audio, harness, tone
from takes import HEADER_BYTES, make_tape

from spool.cli import main
from spool.limits import BYTES_PER_FRAME, RATE, Limits
from spool.reconcile import reconcile
from spool.take import RECORD_FILE, create_take_dir, load_take

TESTS = Path(__file__).parent
BYTES_PER_SECOND = RATE * BYTES_PER_FRAME
DEADLINE_S = 30.0


def wait_for_bytes(path: Path, size: int, child: subprocess.Popen) -> int:
    """The size of ``path`` once it is at least ``size``, while the child runs."""
    give_up_at = time.monotonic() + DEADLINE_S
    while time.monotonic() < give_up_at:
        assert child.poll() is None, "the recorder ended by itself"
        if path.is_file() and path.stat().st_size >= size:
            return path.stat().st_size
        time.sleep(0.05)
    raise AssertionError(f"{path} never reached {size} bytes")


def test_sigkill_then_status_warns(tmp_path, monkeypatch, capsys):
    library = tmp_path / "tapes"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no real configuration
    monkeypatch.setenv("SPOOL_LIBRARY", str(library))
    source = os.pathsep.join((str(TESTS.parent / "src"), str(TESTS)))
    take_dir = library / "002" / "takes" / "01"
    child = subprocess.Popen(
        [sys.executable, str(TESTS / "killable.py"), str(library)],
        env=os.environ | {"PYTHONPATH": source},
    )
    try:
        segment = take_dir / "seg-001.wav"
        seen = wait_for_bytes(segment, HEADER_BYTES + BYTES_PER_SECOND, child)
        assert main(["status"]) == 0  # while it records, the take is left alone
        assert "take 01  recording" in capsys.readouterr().out
        assert load_take(take_dir).status == "recording"
    finally:
        child.kill()
        child.wait()

    assert main(["status"]) == 0

    out, err = capsys.readouterr()
    assert "warning: tape 002 take 01 was interrupted" in err
    assert "take 01  interrupted (killed)" in out
    record = load_take(take_dir)
    assert record.segments[0].frames >= (seen - HEADER_BYTES) // BYTES_PER_FRAME


def test_simulated_power_cut_within_bound(tmp_path):
    """Only what was synced survives; the cut is made when the most is unsynced."""
    audio = tone(-12, 7.0)
    take_dir = tmp_path / "002" / "takes" / "01"
    segment = take_dir / "seg-001.wav"
    synced = [0]
    worst = []  # (unsynced, recorded, record, segment as the disk holds it)

    def fsync(descriptor):
        os.fsync(descriptor)
        found = os.fstat(descriptor)
        if stat.S_ISREG(found.st_mode):
            synced[0] = found.st_size

    def show(seconds, peak):
        unsynced = seconds - (synced[0] - HEADER_BYTES) / BYTES_PER_SECOND
        # Of the cuts after some audio was synced, the one that loses the most.
        if synced[0] > HEADER_BYTES and (not worst or unsynced > worst[0][0]):
            on_disk = segment.read_bytes()[: synced[0]]
            record = (take_dir / RECORD_FILE).read_bytes()
            worst[:] = [(unsynced, seconds, record, on_disk)]

    harness(tmp_path, [Audio(audio)], fsync=fsync, show=show)
    [(_, recorded_s, record_bytes, on_disk)] = worst
    after = tmp_path / "after"
    cut = create_take_dir(make_tape(after), 1)
    (cut / RECORD_FILE).write_bytes(record_bytes)
    (cut / "seg-001.wav").write_bytes(on_disk)

    [(_, recovered)] = reconcile(after)

    assert (recovered.status, recovered.stop_reason) == ("interrupted", "killed")
    kept = recovered.segments[0].frames
    assert 0 < recorded_s - kept / RATE <= Limits().loss_bound_s
    content = (cut / "seg-001.wav").read_bytes()[HEADER_BYTES:]
    assert content == audio[: kept * BYTES_PER_FRAME] and kept > 0
