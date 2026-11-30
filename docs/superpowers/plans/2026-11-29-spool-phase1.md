# Spool Phase 1: Supervised Capture and Masters — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `spool new`, `record`, `status` and `import`, producing untouched lossless masters that survive crashes, disconnects and a full disk, and that never contain another input.

**Architecture:** Spool reads raw PCM from a capture backend and writes the WAV segments itself, so it controls flushing, sees frames stop arriving, and can check the input's identity before any frame reaches a master. The backend sits behind three small interfaces (`Player`, `Stream`, `Mixer`), so Tasks 1–12 run entirely on synthetic audio. The real backend (Task 13) is chosen by tests on the real player, which the owner runs once the player is free.

**Tech Stack:** Python 3.12 or newer, uv, pytest, ruff, numpy, scipy, tomli-w. External programs, used by the backend, alerts and keep-awake: the chosen capture and mixer tools, `systemd-inhibit`, `notify-send`, a sound player, `distrobox-host-exec` inside a container.

**Spec:** `docs/superpowers/specs/2026-11-29-spool-design.md`

## Global Constraints

- Audio: 48 kHz, 16-bit, stereo; one recording per segment (192000 bytes/s).
- Masters are never modified. Existing takes are never overwritten. Nothing of the owner's is deleted.
- No audio from any other input may reach a master. Spool never falls back to another microphone.
- A take is `complete` only after its data is durably on disk.
- Calibration target: peaks between -9 and -6 dBFS with no full-scale samples. Gain stays fixed for the take.
- Startup deadline 15 minutes. Capture cap from first audio: 1.5 x tape length + 15 minutes, or 195 minutes if unknown. Long silence (10 minutes) and repeats only alert.
- Library default `~/Music/tapes`; refused if its resolved path is inside a source checkout. Temporary files and logs stay in the library.
- Nothing leaves the machine. Phase 1 needs no network after `uv sync`, and does not depend on `spool setup`.
- Public repository: no family names, tape contents, private project names, audio or transcripts. Test fixtures are generated in code.
- **No automated test opens a real audio device**, plays a sound, sends a desktop notification or inhibits sleep.
- While a tape is being recorded with the prototype scripts: no audio device or volume access, no unplugging, no filling the disk, no suspend or audio service restarts, `~/Music/tapes/` is read-only, no heavy disk load. Synthetic audio in tests stays a few seconds long.
- Files under 800 lines, functions under 50, frozen dataclasses for records, test-first, coverage at least 80%.
- Work on a branch `feat/phase-1`. Commit per task. Push only when the owner asks.

## Decisions this plan makes

| Topic | Value |
|---|---|
| Flush (fsync) interval; loss bound after crash or power cut | 2 s; at most 5 s lost. Loss is the flush interval plus the longest capture-loop pass, so no pass may approach 3 s |
| Stall deadline (no frames, player present) | 10 s |
| Wait for the same player to return | 300 s |
| "First audio" | After a 20 Hz high-pass, the louder channel's RMS above -55 dBFS for 3 s (0.25 s blocks), or the owner presses Enter to confirm play. The startup timer runs from arming. |
| Dead channel | One channel below -68 dBFS RMS or all zeros while the other is above -45, for 10 s. A channel 10–15 dB quieter is healthy. |
| Clipping | Any full-scale sample, or at least 3 flat runs of 8 or more identical samples (peak at least -12 dBFS), starting within 1 s of each other, each at the highest or lowest value its channel holds from the start of the first run to the end of the last |
| Exact zeros | Both channels zero for 1 s |
| Long silence | After first audio, at least 90% of 0.25 s blocks in a rolling 10 minutes below -55 dBFS RMS on both channels, so clicks on blank tape do not reset it |
| Disk | Preflight needs (900 s + cap) × 192000 bytes + 1 GiB free. Checked every 10 s: alert below 1 GiB, stop below 512 MiB. A 16 MiB reserve file frees space to save state. |
| Import | Argument order; one gap per join: seconds, `0`, or `unknown` (default). Same files again is a no-op. |

## Review Focus

1. Ctrl-C or a closed terminal also signals a capture child, which then looks like a disconnect. Expected: a clean stop with the real reason (Tasks 6, 11, 13).
2. `record` runs while something else holds the player. Expected: refusal before the volume is touched (Tasks 9, 11).
3. Re-plugging or the desktop changes the input volume mid-take. Expected: calibrated gain restored, take flagged (Task 7).
4. The capture buffer overruns and audio is silently dropped. Expected: alert and flag (Tasks 7, 13).
5. The library already holds a non-Spool folder with that tape number. Expected: `new` refuses and changes nothing; `status` does not treat it as a tape (Tasks 1, 3).

## File Structure

```
pyproject.toml
src/spool/
  limits.py     every threshold and timing above
  settings.py   library path and player identity from env/config
  library.py    safe paths, tape folders          fsutil.py   atomic, durable writes
  card.py       card.toml                         notice.py   warnings
  wav.py        crash-safe segment writer         take.py     take records
  lock.py       one recording at a time           reconcile.py  recovery
  status.py     status text                       importer.py   import
  levels.py     signal measurements               monitor.py    live alert conditions
  repeat.py     repeat alert only
  audio/base.py     Identity, Player, Stream, Mixer
  audio/__init__.py make_backend(settings)
  audio/<backend>.py   Task 13
  recorder.py   capture loop     faults.py  disconnect/stall/move/disk handling
  calibrate.py  preflight.py  alerts.py  awake.py  record_cmd.py  cli.py
tests/          one test_<module>.py per module, fakes.py, conftest.py, killable.py
```

`sides.py` belongs to a separate side-detector branch. Do not create it.

---

### Task 1: Scaffold, library safety, cards and `spool new`

**Files:** Create `pyproject.toml` (`requires-python = ">=3.12"`), `src/spool/{__init__,limits,settings,fsutil,library,card,cli}.py`, `tests/conftest.py`, `tests/test_{limits,library,card,cli_new}.py`.

If `pyproject.toml` already exists on `main` (the side-detector work merged), extend it instead of replacing it.

**Interfaces — Produces:**
- `Limits` (frozen): `startup_s=900.0, silence_s=600.0, stall_s=10.0, reconnect_s=300.0, flush_s=2.0, loss_bound_s=5.0, disk_check_s=10.0, disk_floor_bytes=512*2**20, disk_warn_bytes=2**30, disk_margin_bytes=2**30, reserve_bytes=16*2**20, first_audio_db=-55.0, first_audio_s=3.0, dead_db=-68.0, live_db=-45.0, dead_s=10.0, zeros_s=1.0`; module constants `RATE=48000, CHANNELS=2, BYTES_PER_FRAME=4`; `cap_seconds(tape_minutes: int | None) -> float`
- `Settings(library: Path, usb_id: str = "2034:0105", serial: str = "IM10000001")`; `load_settings(env: Mapping[str,str], config_path: Path) -> Settings` — `SPOOL_LIBRARY` beats `~/.config/spool/config.toml` beats `~/Music/tapes`
- `write_json(path: Path, data: dict) -> None` (temp file in the same folder, fsync, `os.replace`, fsync folder); `read_json(path) -> dict`; `fsync_dir(path)`
- `LibraryError`; `safe_path(path: Path) -> Path` — resolves symlinks, refuses anything under a folder holding a `.git` entry beside a `pyproject.toml` whose project name is `spool`; `tape_dir(root: Path, number: str) -> Path` (`number` matches `\d{3}`); `is_spool_tape(path) -> bool` (has a `state` file)
- `Card` (frozen): `number, label, title="", date="", people=(), places=(), languages=(), content="", tape_minutes: int | None=None, slides=False, notes=""`; `save_new(path, card)` (exclusive create); `load_card(path) -> Card`
- `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Write failing tests**

```python
def test_cap_seconds():
    assert cap_seconds(60) == 105 * 60 and cap_seconds(None) == 195 * 60
    assert Limits().startup_s == 900 and Limits().silence_s == 600

def test_refuses_library_inside_checkout_even_via_symlink(tmp_path): ...
    # fake checkout (.git + pyproject name="spool"); a symlink outside pointing in -> LibraryError
def test_tape_folder_symlinked_into_checkout_is_refused(tmp_path): ...
def test_card_round_trips_quotes_and_unicode(tmp_path): ...
    # label 'Año "uno" \\ due' loads back equal
@pytest.mark.parametrize("bad", [0, -1, 181, "sixty"])
def test_card_rejects_bad_tape_length(tmp_path, bad): ...  # error names file and key
def test_new_creates_card_and_state(tmp_path): ...
    # prompts answered "label", "y" -> card.toml, state == {"version": 1}, takes/ ; exit 0
def test_new_refuses_foreign_folder(tmp_path): ...
    # pre-existing 002/ with a file -> exit 1, folder byte-for-byte unchanged
def test_new_refuses_existing_tape(tmp_path): ...
```

`conftest.py` adds an autouse guard that raises if `subprocess.Popen` starts any of `arecord, aplay, amixer, parec, pactl, paplay, pw-record, pw-play, canberra-gtk-play, notify-send, systemd-inhibit, distrobox-host-exec, ffmpeg` from outside the test's temp folder, plus a test that proves the guard fires.

- [ ] **Step 2:** `uv sync && uv run pytest -q` — expect import errors.
- [ ] **Step 3: Implement the modules,** with the console script `spool = spool.cli:main`. `tape_minutes` is 1–180; unknown is written as a commented-out line. `new` prompts for the label and "slides (y/n)".
- [ ] **Step 4:** `uv run pytest -q && uv run ruff check .` — all pass.
- [ ] **Step 5:** Commit `feat: add library, tape cards and spool new`.

---

### Task 2: Crash-safe WAV writer

**Files:** Create `src/spool/wav.py`, `tests/test_wav.py`.

**Interfaces — Produces:**
- `WavWriter(path: Path, now: Callable[[], float], flush_s: float, fsync=os.fsync, write=os.write)`; `append(pcm: bytes) -> None` (whole frames only, else `ValueError`); `frames: int`; `close() -> int` (patches header, fsyncs file and folder, returns frames on disk)
- `recover_wav(path: Path, fsync=os.fsync) -> int` — for unfinished segments only: drop a trailing partial frame, patch the header sizes, return frames

- [ ] **Step 1: Write failing tests**

```python
def test_closed_file_reads_back_exactly(tmp_path): ...      # stdlib wave: 48000/2/2, bytes equal
def test_refuses_to_overwrite(tmp_path): ...                # FileExistsError, original intact
def test_creation_is_durable_before_first_append(tmp_path): ...  # fsync spy: file and folder
def test_flushes_at_interval(tmp_path): ...                 # fake clock: fsync at >= 2 s
def test_unclosed_file_recovers_all_written_frames(tmp_path): ...
def test_power_cut_loses_at_most_bound(tmp_path): ...
    # spy records size at each fsync; append 12 s in 0.25 s blocks; truncate to last
    # synced size; appended - recover_wav(path)/48000 <= 5.0
def test_recover_drops_partial_frame(tmp_path): ...
def test_short_write_is_completed_and_enospc_propagates(tmp_path): ...
    # write stub returns half, then raises OSError(ENOSPC); close() still yields a readable file
```

- [ ] **Step 2:** `uv run pytest tests/test_wav.py -q` — fails.
- [ ] **Step 3: Implement.** Unbuffered `os.write`; `close` derives the frame count from the file size.
- [ ] **Step 4:** Same command — passes.
- [ ] **Step 5:** Commit `feat: add crash-safe segment writer`.

---

### Task 3: Take records, recording lock, recovery and `status`

**Files:** Create `src/spool/{notice,take,lock,reconcile,status}.py`; modify `cli.py`; tests for each.

**Interfaces — Produces:**
- `Notice(kind: str, at_s: float, message: str)`; `KINDS`: `clipping, channel_lost, zeros, silence, repeat, no_frames, disconnected, moved, resumed, gain_changed, overrun, disk_low, disk_full, startup_timeout, cap_reached, interrupted`
- `Segment(file: str, frames: int, gap_before_s: float | None)` — `0.0` for the first, `None` for unknown
- `TakeRecord(number: int, source: str, status: str, stop_reason: str | None=None, segments=(), gain_db: float | None=None, calibration: dict | None=None, notices=(), flags=(), source_sha256=())` — `source`: `recorded|imported`; `status`: `recording|complete|interrupted`
- Stop reasons: `owner, cap` end `complete`; `startup_timeout, disconnect, stall, moved, disk_full, terminated, error, killed` end `interrupted`. `finish(record, reason) -> TakeRecord` applies that, and adds flag `possibly_truncated` for `cap, disconnect, stall, moved`
- Flags: `possibly_truncated, gap, clipping, channel_lost, overrun, gain_changed, calibration_override, possible_dropout, no_programme`; `add_notice(record, notice) -> TakeRecord` adds the matching flag (`resumed` adds `gap`). `no_programme` has no notice: the recorder adds it at the end of a take whose audio never counted as first audio (play confirmation aside); a take without audio, or recovered after a crash, is not judged
- `next_take_number(tape) -> int`; `create_take_dir(tape, number) -> Path` (`takes/01`, exclusive); `save_take(take_dir, record)`; `load_take(take_dir) -> TakeRecord`
- `Busy`; `RecordingLock.acquire(root) -> RecordingLock` (context manager, `flock` on `<root>/.record.lock`); `.describe(tape: str, take: int)`; `active_take(root) -> tuple[str, int] | None`
- `reconcile(root: Path, save=save_take) -> tuple[tuple[str, TakeRecord], ...]` — newly recovered takes
- `render_status(root: Path) -> str`

- [ ] **Step 1: Write failing tests**

```python
def test_second_lock_is_busy(tmp_path): ...
def test_lock_of_dead_process_is_free(tmp_path): ...
def test_reconcile_leaves_live_take_alone(tmp_path): ...
def test_take_started_during_reconcile_is_left_alone(tmp_path): ...
def test_dead_take_recovers_as_interrupted(tmp_path): ...
    # status "interrupted", stop_reason "killed", flag possibly_truncated, frames match audio
def test_reconcile_finds_segment_missing_from_record(tmp_path): ...   # gap None
def test_reconcile_never_touches_complete_take(tmp_path): ...         # bytes unchanged
def test_status_shows_interrupted_warnings_and_flags(tmp_path): ...
def test_status_shows_each_tapes_step(tmp_path): ...    # no take, captured, interrupted, recording
def test_status_reports_take_folder_without_record(tmp_path): ...
def test_status_lists_foreign_folder_as_not_managed(tmp_path): ...
```

- [ ] **Step 2:** `uv run pytest -q` — new tests fail.
- [ ] **Step 3: Implement.** Order matters: the recorder locks and describes the take before creating it; `reconcile` loads each record first and only then asks `active_take`. A `killed` take also gets `possibly_truncated`. `spool status` reconciles, prints a warning for each newly recovered take, then the table.
- [ ] **Step 4:** `uv run pytest -q` — passes.
- [ ] **Step 5:** Commit `feat: add take records, recovery and status`.

---

### Task 4: Signal levels and live monitor

**Files:** Create `src/spool/{levels,monitor}.py`, `tests/{fakes,test_levels,test_monitor}.py`.

**Interfaces — Produces:**
- `to_frames(pcm: bytes) -> np.ndarray` (int16, shape `(n, 2)`); `HighPass(freq_hz: float, rate=48000)`, callable on float blocks with carried state (`scipy.signal.butter(2, ...)` + `sosfilt`); `rms_db(x) -> float`; `peak_db(frames) -> float`; `has_full_scale(frames) -> bool` (`>= 32767` or `<= -32767`); `flat_topped(frames) -> bool`
- `Monitor(limits: Limits)`; `feed(frames: np.ndarray) -> tuple[Notice, ...]`; `has_first_audio: bool`. One notice per episode; `at_s` counts fed audio
- `fakes.tone(db: float, seconds: float, hz=440.0, right_db: float | None = None) -> bytes`; `fakes.zeros(seconds) -> bytes`

- [ ] **Step 1: Write failing tests** (short thresholds injected through `Limits`)

```python
def test_clipped_below_full_scale_is_flat_topped():   # -2 dB sine clipped at -3.5 dB -> True
def test_clean_sine_is_not_flat_topped():             # -3.5 dB at 440 Hz and at 30 Hz -> False
def test_full_scale_sample_is_clipping():
def test_dead_channel_alerts_once():                  # L -25 dB, R zeros
def test_floor_noise_channel_is_dead():               # R -73 dB
def test_quiet_healthy_channel_is_silent_alert_free():  # L -25, R -40 -> no notices
def test_exact_zeros_alert():
def test_dc_offset_alone_is_silence():
def test_short_click_is_not_first_audio():            # 0.5 s tone
def test_sustained_audio_on_one_channel_is_first_audio():
def test_silence_alert_only_after_first_audio():
def test_clicks_on_blank_tape_still_count_as_silence():  # short loud block every few seconds
def test_silence_alert_rearms_after_sound():
```

- [ ] **Step 2:** `uv run pytest tests/test_levels.py tests/test_monitor.py -q` — fails.
- [ ] **Step 3: Implement** the measurements with the values in "Decisions this plan makes"; all thresholds come from `Limits`.
- [ ] **Step 4:** Same command — passes.
- [ ] **Step 5:** Commit `feat: add level measurements and live alerts`.

---

### Task 5: Repeat alert

**Files:** Create `src/spool/repeat.py`, `tests/test_repeat.py`. Alert only; it never stops a take. If the side-detector branch exposes a loudness envelope by then, reuse it.

**Interfaces — Produces:** `RepeatParams(step_s=0.25, probe_s=180, search_s=900, earliest_s=1200, every_s=60, threshold=0.70, confirmations=3, offset_tolerance_s=2.0, silent_db=-55.0)`; `match_envelope(levels: Sequence[float], p) -> tuple[float, int]` (score, offset in steps); `RepeatDetector(p).feed(frames) -> Notice | None`

- [ ] **Step 1: Write failing tests** on random synthetic envelopes and shrunken parameters: `test_repeat_of_start_scores_high_at_right_offset`, `test_unrelated_audio_scores_below_threshold`, `test_silence_never_matches`, `test_alert_needs_three_consistent_matches`, `test_offset_jump_resets_streak`, `test_alerts_once`, `test_full_size_match_takes_under_200_ms` (default `RepeatParams`; the match runs on the capture loop, so it counts against the loss bound).
- [ ] **Step 2:** `uv run pytest tests/test_repeat.py -q` — fails.
- [ ] **Step 3: Implement,** porting the method of the prototype `autostop.py` (read it in place; do not copy paths or device names): mono, 100 Hz high-pass, RMS dB per step floored at -90; normalised correlation of the latest probe against every start position in the first `search_s`, vectorised with numpy (`sliding_window_view`), not a Python loop; no match when the probe's 90th percentile is below `silent_db`.
- [ ] **Step 4:** Same command — passes.
- [ ] **Step 5:** Commit `feat: add repeat alert`.

---

### Task 6: Recorder — capture and stopping

**Files:** Create `src/spool/audio/{__init__,base}.py`, `src/spool/recorder.py`; extend `tests/fakes.py`; create `tests/test_recorder.py`.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class Identity:
    usb_id: str; serial: str; instance: str      # instance changes on every re-plug
    def same_player(self, other: "Identity") -> bool: ...   # usb_id and serial

class SourceError(Exception); class StreamLost(SourceError)
class PlayerBusy(SourceError)   # another client is already capturing this player

class Stream(Protocol):
    identity: Identity
    def read(self, timeout_s: float) -> bytes: ...        # whole frames; b"" if none arrived
    def current_identity(self) -> Identity | None: ...    # what it is attached to right now
    def overruns(self) -> int: ...
    def close(self) -> None: ...

class Player(Protocol):
    def find(self) -> Identity | None: ...    # None if absent or more than one match
    def open(self, identity: Identity) -> Stream: ...

class Mixer(Protocol):
    def range_db(self, identity) -> tuple[float, float]: ...
    def get_db(self, identity) -> float: ...
    def set_db(self, identity, db: float) -> None: ...

# recorder.py
@dataclass(frozen=True)
class Deps:
    player: Player; mixer: Mixer
    now: Callable[[], float]
    notify: Callable[[Notice], None]
    stop_requested: Callable[[], str | None]     # None, "owner" or "terminated"
    play_confirmed: Callable[[], bool]
    free_bytes: Callable[[Path], int]
    show: Callable[[float, float], None]         # elapsed seconds, peak dBFS
    save: Callable[[Path, TakeRecord], None] = save_take
    fsync: Callable = os.fsync; write: Callable = os.write

def run_take(take_dir: Path, record: TakeRecord, identity: Identity,
             cap_s: float, deps: Deps, limits: Limits,
             repeat: RepeatParams = RepeatParams()) -> TakeRecord
```
Fakes: `FakeClock`; `FakePlayer`/`FakeStream` driven by a script of `Audio(pcm)`, `Stall(seconds)`, `Lost()`, `Moved(to, pcm)`, `Absent(seconds)`, `Overrun()`; `FakeMixer`; `harness(tmp_path, script, **overrides) -> (record, notices, take_dir)`. Reading audio advances the clock by its duration. An exhausted script requests an `"owner"` stop.

- [ ] **Step 1: Write failing tests**

```python
def test_owner_stop_completes_with_exact_audio(tmp_path): ...  # seg-001.wav equals script bytes
def test_complete_is_saved_only_after_segment_is_durable(tmp_path): ...  # call order
def test_startup_timeout_without_audio(tmp_path): ...       # interrupted, alert
def test_enter_confirms_play_and_starts_cap(tmp_path): ...
def test_waiting_does_not_count_against_cap(tmp_path): ...
def test_cap_completes_and_flags_possibly_truncated(tmp_path): ...
def test_silence_and_repeat_alert_but_keep_recording(tmp_path): ...
def test_clipping_keeps_recording_and_flags(tmp_path): ...
def test_stop_wins_over_stream_loss(tmp_path): ...
    # stop already requested and read raises StreamLost -> "owner", no disconnect notice
def test_terminated_is_interrupted(tmp_path): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_recorder.py -q` — fails.
- [ ] **Step 3: Implement the loop** in this order each pass: check stop; `read(0.25)`; if it raised, check stop again before calling it a fault; if bytes arrived, check `current_identity() == stream.identity` **before** writing them; append (the writer and its record entry are created on the first accepted bytes, and the record is saved then); feed monitor and repeat detector; check first audio, startup deadline, cap. Set the gain with `mixer.set_db` and read it back before opening. Notices are appended to the record, saved, and sent to `notify`.
- [ ] **Step 4:** Same command — passes.
- [ ] **Step 5:** Commit `feat: add capture loop and stop rules`.

---

### Task 7: Recorder — disconnect, stall, move, gain and overrun

**Files:** Create `src/spool/faults.py`; modify `recorder.py`; create `tests/test_recorder_faults.py`.

**Interfaces — Produces:** `wait_for_player(identity: Identity, gain_db: float, deps, limits, deadline: float) -> tuple[Stream, bytes] | None` — polls each second, accepts only `same_player`, restores and verifies gain, and returns only once the stream has delivered bytes that pass the identity check; the recorder writes those bytes first.

- [ ] **Step 1: Write failing tests**

```python
def test_player_returning_resumes_new_segment(tmp_path): ...
    # two segments, second gap_before_s ~= outage, notices disconnected+resumed, flag "gap"
def test_player_not_returning_ends_interrupted(tmp_path): ...     # after 300 s, "disconnect"
def test_other_player_is_never_accepted(tmp_path): ...            # different serial
def test_stall_alerts_after_deadline_and_recovers(tmp_path): ...
def test_stall_without_recovery_is_interrupted(tmp_path): ...     # "stall"
@pytest.mark.parametrize("returns", [True, False])
def test_moved_stream_never_reaches_master(tmp_path, returns): ...
    # Moved(other, tone at a distinct frequency): its bytes appear in no segment
def test_owner_stop_during_wait_keeps_fault_reason(tmp_path): ...
def test_cap_and_startup_deadline_apply_during_wait(tmp_path): ...
def test_gain_restored_before_resuming(tmp_path): ...
def test_gain_change_midtake_is_restored_and_flagged(tmp_path): ...
def test_overrun_alerts_and_flags(tmp_path): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_recorder_faults.py -q` — fails.
- [ ] **Step 3: Implement.** On a fault: close the segment durably, add the notice, wait. Gain and overruns are checked every `disk_check_s` seconds and at segment end. A stop during a wait ends the take with the fault's reason.
- [ ] **Step 4:** `uv run pytest -q` — passes.
- [ ] **Step 5:** Commit `feat: handle player faults during capture`.

---

### Task 8: Recorder — disk space, kill and power cut

**Files:** Modify `recorder.py`, `faults.py`; create `tests/{test_recorder_disk,test_crash}.py`, `tests/killable.py`.

**Interfaces — Produces:** reserve file `takes/NN/.reserve` of `limits.reserve_bytes`, allocated with `os.posix_fallocate` at the start and removed at the end of every run.

Disk-full is always simulated through `Deps.write`, `Deps.save` and `Deps.free_bytes`. **Never fill a real disk.** Tests set `reserve_bytes` to a few KiB.

- [ ] **Step 1: Write failing tests**

```python
def test_low_space_alerts_then_stops(tmp_path): ...          # disk_low, then disk_full, interrupted
def test_enospc_on_append_keeps_audio(tmp_path): ...         # readable segment, live alert
def test_enospc_while_closing_segment(tmp_path): ...         # fsync raises once
def test_enospc_while_saving_final_state(tmp_path): ...      # save raises once: reserve freed, retried
def test_persistent_save_failure_is_recovered_later(tmp_path): ...
    # live alert; reconcile() then marks interrupted with audio intact
def test_other_oserror_ends_interrupted_with_alert(tmp_path): ...   # EIO -> "error"
def test_sigkill_then_status_warns(tmp_path): ...
    # subprocess runs killable.py (FakeStream paced in real time); kill after bytes appear;
    # spool status output names the take as interrupted; recovered frames >= bytes seen
def test_simulated_power_cut_within_bound(tmp_path): ...
    # truncate segment to last fsync size; reconcile; loss <= 5 s
```

- [ ] **Step 2:** `uv run pytest tests/test_recorder_disk.py tests/test_crash.py -q` — fails.
- [ ] **Step 3: Implement.** On `ENOSPC` from any of the three: delete the reserve, finalise, save; if saving still fails, alert and leave the record as `recording` for `reconcile`.
- [ ] **Step 4:** `uv run pytest -q` — passes.
- [ ] **Step 5:** Commit `feat: survive full disk, kill and power cut`.

---

### Task 9: Alerts, keep-awake and preflight

**Files:** Create `src/spool/{alerts,awake,preflight}.py`; tests for each.

**Interfaces — Produces:**
- `Alerter(out: TextIO, spawn: Callable[[list[str]], None], in_container: bool)`, callable with a `Notice`; terminal line, desktop notification, sound
- `keep_awake(command: Sequence[str], spawn=subprocess.Popen, settle_s=1.0)` context manager raising `AwakeError`; `inhibit_command(in_container: bool) -> list[str]` (`systemd-inhibit --what=sleep:idle:handle-lid-switch --who=spool --why=recording cat`, prefixed `distrobox-host-exec` in a container)
- `PreflightError(problems: tuple[str, ...])`; `preflight(player, free_bytes, library: Path, cap_s: float, required: Sequence[str], limits, now, which=shutil.which) -> Identity`

- [ ] **Step 1: Write failing tests**

```python
def test_alert_is_printed_and_dispatched(): ...        # spawn spy sees notify and sound argv
def test_alert_never_raises_or_blocks(): ...           # spawn raises; out raises BrokenPipeError
def test_inhibit_that_exits_early_is_an_error(): ...
def test_inhibit_released_on_exit(): ...               # stdin closed
def test_preflight_names_every_missing_tool(): ...
def test_preflight_missing_player(): ...
def test_preflight_busy_player(): ...                  # FakePlayer.open raises PlayerBusy
def test_preflight_player_with_no_frames(): ...
def test_preflight_needs_longest_take_plus_margin(): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_alerts.py tests/test_awake.py tests/test_preflight.py -q` — fails.
- [ ] **Step 3: Implement.** Alerts spawn detached processes without waiting, in one module so phone alerts can be added later. Preflight opens the stream, reads until bytes arrive or `stall_s`, and closes it; it takes no mixer, so it cannot change the volume.
- [ ] **Step 4:** Same command — passes.
- [ ] **Step 5:** Commit `feat: add alerts, keep-awake and preflight`.

---

### Task 10: Calibration

**Files:** Create `src/spool/calibrate.py`, `tests/test_calibrate.py`.

**Interfaces — Produces:** `CalibrationResult(ok: bool, gain_db: float, peak_db: float, channel_rms_db: tuple[float, float], problems: tuple[str, ...])`, saved whole as the take's `calibration`; `calibrate(stream, mixer, limits, window_s=15.0, max_rounds=6) -> CalibrationResult`

- [ ] **Step 1: Write failing tests** with a `FakeStream` whose amplitude follows `FakeMixer` gain:
  `test_lowers_gain_into_target`, `test_raises_gain_into_target`, `test_final_peak_between_minus_9_and_minus_6`, `test_too_quiet_at_max_gain_fails`, `test_clipping_before_volume_control_fails` (flat tops persist at minimum gain), `test_dead_channel_fails`, `test_quiet_healthy_channel_passes`, `test_moved_stream_aborts_without_more_gain_changes`, `test_gain_that_does_not_read_back_fails`.
- [ ] **Step 2:** `uv run pytest tests/test_calibrate.py -q` — fails.
- [ ] **Step 3: Implement.** Per round: discard 0.5 s after a gain change, measure `window_s`. Full scale or flat top: lower 3 dB. Otherwise, if outside -9..-6, move by `-7.5 - peak`, clamped to the range. Fail when clamping prevents a needed change or rounds run out.
- [ ] **Step 4:** Same command — passes.
- [ ] **Step 5:** Commit `feat: add level calibration`.

---

### Task 11: `spool record`

**Files:** Create `src/spool/record_cmd.py`; modify `cli.py`, `audio/__init__.py`; create `tests/test_record_cmd.py`.

**Interfaces — Produces:** `make_backend(settings) -> tuple[Player, Mixer, tuple[str, ...]]` (third item: required programs; raises `SourceError("no capture backend yet")` until Task 13); `record(number: str, settings, backend, io, limits) -> int` where `io` bundles `ask(prompt) -> str`, `out`, clock, alerter, keep-awake and signal source so tests replace them.

Order: reconcile and warn → load card → lock → keep awake → preflight → "play a loud passage, press Enter" → calibrate → on failure continue only if the owner types `override` → close the calibration stream → number, describe, create and save the take → "press play (Enter to confirm)", no rewind needed → `run_take` → summary. Exit 0 complete, 2 interrupted, 1 refused, 130 cancelled before the take exists.

- [ ] **Step 1: Write failing tests**

```python
def test_happy_path_creates_complete_take(tmp_path): ...
def test_interrupted_previous_take_is_warned(tmp_path): ...
def test_busy_player_leaves_mixer_untouched(tmp_path): ...
def test_refuses_while_another_recording_holds_lock(tmp_path): ...
def test_missing_tool_or_awake_failure_does_not_record(tmp_path): ...
def test_failed_calibration_without_override_creates_no_take(tmp_path): ...
def test_override_is_saved_and_flagged(tmp_path): ...
def test_second_run_adds_take_02_and_keeps_01(tmp_path): ...
def test_log_is_written_inside_the_tape_folder(tmp_path): ...  # logs/take-01.log holds every notice
def test_ctrl_c_during_prompt_exits_130(tmp_path): ...
@pytest.mark.parametrize("sig,status", [(SIGINT, "complete"), (SIGTERM, "interrupted"), (SIGHUP, "interrupted")])
def test_signal_finalises_take(tmp_path, sig, status): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_record_cmd.py -q` — fails.
- [ ] **Step 3: Implement.** SIGINT → `owner`; SIGTERM and SIGHUP → `terminated`; handlers only set a flag. Poll stdin with `select` for the Enter confirmation. `show` rewrites one line with elapsed time and level. Each notice is also appended to `logs/take-NN.log` (resolved with `safe_path`).
- [ ] **Step 4:** `uv run pytest -q` — passes.
- [ ] **Step 5:** Commit `feat: add spool record`.

---

### Task 12: `spool import`

**Files:** Create `src/spool/importer.py`; modify `cli.py`; create `tests/test_importer.py`.

**Interfaces — Produces:** `ImportRefused`; `import_take(tape: Path, files: Sequence[Path], gaps: Sequence[float | None], fsync=os.fsync) -> tuple[TakeRecord, bool]` (False: already imported). CLI: `spool import 001 FILE... [--gap SECONDS|unknown]...`, one `--gap` per join or none at all.

- [ ] **Step 1: Write failing tests**

```python
def test_two_files_become_two_segments_with_gap(tmp_path): ...  # gaps (0.0, 0.6), bytes identical
def test_gap_defaults_to_unknown(tmp_path): ...
def test_wrong_gap_count_is_refused(tmp_path): ...
@pytest.mark.parametrize("flaw", ["44100", "mono", "24bit", "truncated", "not_wav", "empty"])
def test_bad_file_creates_no_take(tmp_path, flaw): ...          # also when only the second is bad
def test_wav_with_extra_chunk_is_accepted(tmp_path): ...      # LIST chunk before data
def test_originals_unchanged(tmp_path): ...                     # bytes and mtime
def test_same_files_again_is_a_noop(tmp_path): ...
def test_interrupted_copy_leaves_no_take_and_retry_works(tmp_path): ...
def test_unknown_tape_is_refused(tmp_path): ...
```

- [ ] **Step 2:** `uv run pytest tests/test_importer.py -q` — fails.
- [ ] **Step 3: Implement.** Validate all files first with stdlib `wave`, never assuming a 44-byte header (`truncated` means fewer frames can be read than the header declares), check free space, copy into `takes/.partial-<random>/`, verify SHA-256, fsync, save a `complete` imported record, rename to `takes/NN`. Leftover partial folders are reported by `status`, not deleted.
- [ ] **Step 4:** `uv run pytest -q --cov=spool --cov-report=term-missing` — passes, coverage ≥ 80%.
- [ ] **Step 5:** Commit `feat: add spool import`.

---

### Task 13: Capture backend (needs the real player)

**Do not start until the owner says the player is free.** Hardware steps are run by the owner, or with their go-ahead each time.

**Files:** Create `docs/hardware-checks.md`, `src/spool/audio/<alsa|pulse>.py`, `tests/test_backend.py`; modify `audio/__init__.py`.

**Interfaces — Consumes** Task 6's `Player`, `Stream`, `Mixer`. **Produces** `make_backend(settings)`.

- [ ] **Step 1: Compare the two candidates** and record commands and observed output in `docs/hardware-checks.md`:
  - **A, ALSA direct:** `arecord -D hw:<card>,0 -f S16_LE -r 48000 -c 2 -t raw`; card found by USB id in `/proc/asound/card*/usbid` and serial in sysfs; `instance` from `usbbus`; gain through `amixer` control `Mic Capture Volume` (kernel reports -10.5 to +12 dB). Needs `alsa-utils` and access to `/dev/snd` from where Spool runs.
  - **B, sound server:** `parec`/`pw-record` on the named source with moving, reconnecting and fallback disabled; `current_identity()` reports the source the stream is attached to; gain through the server's source volume.
- [ ] **Step 2: Apply the gate.** A candidate passes only if: (1) a live stream cannot be moved to another input, or every move is reported before its frames are accepted, including a move there and back between two checks; (2) unplugging never yields frames from another input; (3) it opens native 48 kHz S16_LE without resampling (the device also offers 24-bit, so confirm what was actually opened); (4) gain can be set, read back and holds during capture; (5) `open` raises `PlayerBusy` whenever another client is already capturing this source or device, before any mixer call. Under B the server lets several clients share a source, so this needs an explicit check for existing capture streams. Under A the server holds the device while any client uses it, so expect "device busy"; if the server also holds it when idle, the owner changes its configuration after recording ends (no service restarts before then). Check where gain acts by recording the same loud passage at the lowest and highest gain and testing both for flat tops. **If neither passes, stop and tell the owner.**
- [ ] **Step 3: Write failing tests** against a fake program on a temp path and (for A) fake `/proc` and sysfs trees, with mixer output copied from Step 1: `test_command_names_exact_device_never_default`, `test_two_matching_players_finds_none`, `test_replug_changes_instance`, `test_card_number_reused_by_other_device_is_detected`, `test_child_runs_in_own_session`, `test_child_exit_raises_stream_lost`, `test_busy_raises_player_busy`, `test_other_capturing_client_is_busy`, `test_overrun_message_is_counted`, `test_partial_frames_are_held_back`, `test_pipe_is_drained_while_consumer_is_slow`, `test_gain_round_trips`.
- [ ] **Step 4: Implement the passing candidate only.** A reader thread drains the child's pipe into a queue so a slow fsync cannot overrun capture; the capture buffer is at least 2 s; the child starts with `start_new_session=True`.
- [ ] **Step 5:** `uv run pytest -q && uv run ruff check .` — passes.
- [ ] **Step 6:** Commit `feat: add capture backend`.

---

### Task 14: Hardware acceptance and documentation

**Files:** Modify `docs/hardware-checks.md`, `README.md`.

The owner runs these on the real player. Record pass or fail for each.

- [ ] Unplug mid-take and return within 5 minutes: two segments, gap recorded, alert heard and seen.
- [ ] Unplug and leave it out: take ends interrupted with an alert.
- [ ] With a stream running, try to move it to a built-in microphone while making noise there: none of it is in any segment.
- [ ] `kill -9` the recorder: `status` warns, audio plays to within 5 s of the kill.
- [ ] Close the terminal mid-take: segment is readable, take interrupted.
- [ ] Leave it past the idle-sleep time and close the lid: still recording.
- [ ] Calibrate on a real tape; no flat-top alert at the chosen gain, or the finding is written down.
- [ ] Capture tapes 2 to 4 end to end under supervision, as the spec requires; compare each to its tape by listening at the start, the flip and the end. If they have already been recorded with the prototype, ask the owner which tapes stand in and update the spec.
- [ ] README: replace "design stage" with install steps (`uv sync`, required programs), the four commands and the recovery behaviour; mark `review` and `process` as not yet built.
- [ ] Commit `docs: record hardware acceptance and usage`.

---

## Spec coverage

| Spec requirement (phase 1) | Task |
|---|---|
| `new`, card, folder, library refusal | 1 |
| Durable writing, loss bound | 2, 8 |
| Take states, reconcile, one recording, `status` | 3 |
| Clipping, channel, zeros, silence, first audio | 4 |
| Likely repeat alert | 5 |
| Startup deadline, cap, stop reasons, Ctrl-C | 6, 11 |
| Disconnect, stall, move, resume, fixed gain | 7 |
| Disk full including finalising and saving state | 8 |
| Alerts, keep awake, preflight | 9, 11 |
| Calibration and override | 10, 11 |
| `import` | 12 |
| Pinned input (backend gate), where gain acts | 13 |
| Supervised tapes, real-device checks | 14 |
