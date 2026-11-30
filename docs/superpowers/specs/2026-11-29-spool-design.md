# Spool: cassette recording workflow (design)

Date: 2026-11-29. Status: approved.

## Intent
A family has about 50 cassette tapes. Some accompany 35mm slides and will become
videos; others will live in a searchable family repository. Spool turns each tape
into a preserved master, listening copies and draft transcripts, with as little
hands-on time as possible. One person does all recording.

## Goals
- Per tape: label it, insert it, run a command, press play, walk away. Walking
  away is reached in phase 3; until then the owner stops each recording.
- One folder per tape that remembers progress; any step can be rerun after a
  failure, crash or power cut.
- Preserve an untouched lossless stereo master of everything captured.
- Produce side A and side B (lossless), one MP3, and draft transcripts (SRT, VTT,
  LRC, text) timed to that MP3.

## Non-goals (this version)
- Making slide videos, detecting slide-change cues, or scanning slides.
- Publishing to any archive or website. How tapes join the family repository is
  undecided; Spool only has to keep text, timestamps and audio for later.
- A graphical interface; multiple users or players recording at once.
- Backups: the owner handles them.
- Correcting transcripts to publication quality.

## Anti-goals (failure even if it "works")
- Losing or altering captured audio.
- Silently producing a bad recording (clipped, silent, truncated, disconnected,
  or from the wrong input).
- Presenting guessed transcript text or guessed side splits as verified.
- Showing outputs as current when the cuts or settings behind them have changed.
- Sending audio or transcripts off the machine.

## Approaches considered
| Approach | Trade-off |
|---|---|
| **One command-line tool with per-tape progress (chosen)** | Resumable; needs building and tests |
| Chain the prototype scripts | Fast; owner tracks progress and failures |
| Web interface | Friendlier; much more to build and maintain |

## Build phases
Each phase is usable on its own and is planned and built in order.

1. **Supervised capture and masters:** `new`, `record`, `status`, `import`;
   crash recovery, device checks, monitoring and alerts.
2. **Review, export, transcripts:** `review`, `process`, `setup`; verified
   lossless sides, MP3, primary transcript.
3. **Gated features,** each enabled only when its own test passes: automatic
   stopping; gap filling; replacing WAV masters with FLAC.

## Commands
| Command | Behaviour |
|---|---|
| `spool setup` | Fetch speech models and check dependencies; the only step that downloads |
| `spool new 002` | Create the folder and card; prompt for the label and slides yes/no |
| `spool record 002` | Preflight, level calibration, record a new take, monitor |
| `spool review 002` | Choose a take, propose side cuts, play excerpts, accept or edit |
| `spool process 002` / `--all` | Export and transcribe reviewed tapes; suits overnight runs |
| `spool status` | Every tape: step, warnings, interrupted takes, superseded outputs |
| `spool import 001 <files>` | Copy existing raw captures in as a take (several files become segments, with any gap recorded); originals are left untouched and earlier outputs are not adopted |

## Tape folder
Library root is configurable, default `~/Music/tapes`. Spool refuses a library
whose resolved path (following symlinks) is inside its source checkout.
Temporary files and logs also stay in the library.

```
002/
  card.toml      hand-editable: number, label as written, title, date (may be
                 approximate), people, places, languages, content
                 (speech/music/mixed), tape length, slides yes/no, notes
  state          machine-owned progress; never mixed with the card
  takes/01/      one recording attempt: master segments, never modified, plus
                 its record (gain, channel results, warnings, stop reason)
  audio/         side-a.flac, side-b.flac
  listen/        002.mp3 and its 002.srt .vtt .lrc .txt, together so players
                 pair them; gap-filled versions as 002.filled.*
  slides/        reserved for later
  logs/
```

## Recording
### Preflight
- The named player is present with the expected stereo format.
- Free disk covers the longest possible take (about 700 MB per hour of WAV) with
  margin; that space is reserved or rechecked while recording.
- No other recording is running. Existing takes are never overwritten.
- The tools and services that capture needs, including keeping the computer
  awake, are present and working. A missing one is named and recording does not
  start. Phase 1 relies on this check, not on `spool setup`.

### Calibration
The owner plays a loud passage from whichever side is loaded. Spool sets the
input volume so peaks land between -9 and -6 dBFS with no full-scale samples
(headroom for a louder passage elsewhere on the tape). No rewind follows: a take
may start at any point of the tape, and the player loops through both sides. Gain
stays fixed for the take.

Audio may clip before the volume control, which a peak limit would not show.
Phase 1 must find out where gain acts on this player and test for flat-topped
waveforms below full scale. Both channels are checked for overload and loss
during calibration and throughout capture.

Calibration fails if no volume puts peaks in that range without full-scale
samples, or if overload, flat-topped waveforms or a missing channel persist.
Recording then starts only if the owner explicitly overrides; the failed check
and the override are saved with the take, which is flagged. A quiet but healthy
channel is not a missing one.

### Capture
- One 48 kHz 16-bit stereo recording per segment. Keep the computer awake.
- Recording starts before the owner presses play. Ctrl-C stops safely. The
  terminal shows elapsed time and level.
- The input is pinned to the player, identified positively at every open and
  watched while recording. Spool must never fall back to another microphone. No
  audio from another input may reach a master, even when the audio system moves a
  live stream, with or without a disconnect. This gates phase 1: if the chosen
  audio backend cannot enforce it, change the backend.
- If clipping occurs during capture, keep recording, alert, and flag the take so
  the owner can re-record after review.
- Audio is flushed to disk as it goes. A crash or power cut leaves everything
  already flushed recoverable, and loses at most a bounded last stretch; the
  phase 1 plan sets and tests that bound. A take is marked complete only after
  its data is durably on disk.
- On start, Spool reconciles files with state, leaving a take that is still being
  recorded alone. Unfinished takes are recovered where possible and shown as
  interrupted, never as complete. A killed process or a power cut cannot raise an
  alert itself, so the next `record` or `status` warns about the take.

### Alerts and monitoring
A sound and a desktop notification, plus a message in the terminal. Phone
notifications are a later option (below). Alert on: clipping; a channel dropping
out; audio frames not arriving (not just a file that grows); a run of exact
zeroes; disk running out; player disconnected; long silence; a likely repeat.
Warnings are saved with the take and shown by `status`.

If a segment holds noticeably less audio than the time it spans, allowing for
delay and clock drift, Spool alerts once for that segment, flags the take
"possible dropout" and goes on recording.

A disconnect, a stream moved to another input, or a stall (frames stop arriving
while the player is still present) closes the current segment and alerts. Spool
then waits a limited time for the same, positively identified player. If it
delivers audio again, capture resumes into a new segment, the missing stretch is
recorded and the take stays flagged. If not, the take ends as interrupted, with
an alert. The phase 1 plan sets and tests the stall deadline and the wait.
Running out of space ends the take as interrupted. A side is never stitched
across a gap: the owner records a new take. Earlier takes are kept and the owner
picks one in review.

### Stopping
- **Startup deadline:** if no audio arrives within 15 minutes, stop and alert.
  Waiting for play does not count against the capture cap.
- **Capture cap,** from the first audio: 1.5 times the tape length on the card
  plus 15 minutes, or 195 minutes if unknown. A take may start anywhere on the
  tape, so the cap leaves time for the side it started on to play whole.
- **Silence (10 minutes) and repeats** only raise an alert suggesting a stop,
  until automatic stopping passes its phase 3 test. The repeat check compares the
  latest few minutes with the start (auto-reverse loops forever).
- The stop reason is saved. A take ended by a cap, an unrecovered stall or
  disconnect, or an automatic rule is flagged "possibly truncated" until the
  owner reviews it.
- A take whose audio held no programme (hiss only, for example) is flagged
  "no programme", however it ended; its status and stop reason are unchanged.
  Programme means what starts the capture cap as "first audio", except that
  confirming play does not count. All segments count together. A take without
  audio, or one recovered after a crash, is not judged.

Stopping late is acceptable (extra audio is trimmed in review). Stopping early is
not.

## Review
- The take is shown as a timeline of segments with any gaps explicit.
- Propose each side's start and end from long quiet gaps and repeat matching. A
  quiet passage can look like a flip, so show what lies outside the proposed
  sides before the owner accepts.
- Playback happens only when the owner asks. If the speakers are muted, ask
  before unmuting, and restore mute and volume afterwards.
- A take may start mid-side. A side is taken from the pass that holds it whole.
- Each accepted side is stored as a take and an exact sample range. A missing
  side is recorded as absent. A side may not cross a gap. Cuts are generous.
  Blank stretches inside a side are allowed.
- A take with channel or clipping warnings needs an explicit decision before
  processing. Review can be redone.

## Processing
- FLAC per side, encoded from the accepted sample range. Its decoded audio must
  match that range exactly. Masters are never rewritten.
- MP3: high-pass 50 Hz, light noise reduction, mono, loudness -19 LUFS and true
  peak -1.5 dB per side, 2 s gap between sides, one 96 kbps file. Settings can be
  overridden per tape (for example stereo for music).
- Stereo masters stay, because slide tapes may carry cue signals. Whether they
  do, on which channel and in what form is unknown. This version processes slide
  tapes like any other; their handling is revisited after one is examined.
- Transcript: local speech model, English, Spanish and Italian kept as spoken,
  timed against the decoded final MP3. Check synchronisation on both sides of the
  join. Every export is identified as a draft as far as its format allows, and
  stretches without text are distinguished from silence.
- Gap filling (phase 3) writes only to `002.filled.*`; the primary transcript is
  never changed by it. Recovered lines start with `~`; disagreements show
  `[unclear speech]`. Agreement between two listens is not proof.
- Each output set is tied to its masters, cuts and settings. It is built aside,
  checked, then published as a whole. A change marks the old set superseded.
- Hand edits are detected against what was last generated and are never
  overwritten without asking. `--all` never prompts: it keeps edits, reports
  conflicts and exits non-zero if any tape failed or needs attention.
- Processing works with the network disabled.

## Deleting
Nothing is deleted automatically. Replacing a WAV master with FLAC is a phase 3
feature: only when the owner asks, only after decoded audio is verified identical
and the replacement and state are durable, and only after crash tests show no
point at which the sole copy can be lost.

## Constraints and measured facts (from tape 1, one tape only)
- Laptop: Bazzite host; the prototype ran in a Fedora distrobox container with
  `ffmpeg` and `pactl`; RTX 4070 Laptop GPU, 8 GB. `systemd-inhibit` works via
  `distrobox-host-exec`. Where Spool itself runs is the builder's choice.
- Player: USB `2034:0105`, "Generic USB Microphone", PulseAudio source
  `alsa_input.usb-Generic_USB_Microphone_IM10000001-00.analog-stereo`. It has
  dropped off USB at least twice outside recording. The laptop also has built-in
  microphones.
- Input volume 100% and 63% clipped; 50% peaked at -4.5 dBFS on the test passage.
  Side A of the full capture later showed a possible flat-top indication near
  -3.5 dBFS, not yet investigated.
- After a 20 Hz high-pass (removes a DC offset): stopped player about -73 dB RMS
  or lower; content about -20 to -36 dB. -55 dB separated them.
- Playback was in real time; one side ran about 31 minutes. Side flips showed as
  quiet gaps (below -45 dB) near 31:10 (about 6 s) and 62:40 (about 12 s, broken
  by short blips). After 62:48 side A replayed.
- Repeat detection offline: correlating 180 s of 0.25 s loudness values scored
  0.85-0.95 for true repeats, at most 0.28 for unrelated audio, and 0.70-0.77
  where the window straddled a boundary. Live detection is untested.
- Voice-activity filtering dropped real speech. Turning it off helped; about 11
  of 62.5 minutes still had no text after gap filling. Models invent stock
  phrases over music, and one Italian passage came out in English.
- The speech library needs an older prebuilt audio dependency (`av<15`).
- Prototype scripts in `~/Music/tapes/`: `tape.sh`, `watch.sh`, `export.sh`,
  `transcribe.py`, `fill_gaps.py` (`transcribe.py` and `export.sh` work as run on
  tape 1). Reuse what is sound.

## Success criteria
Tests in this public repository use synthetic audio only. Tests on real tapes read
from the private library.

**Phase 1**
- Killing the process and a simulated power cut each leave audio recoverable
  within the loss bound and a take shown as interrupted, and the next `record` or
  `status` warns about it.
- Cutting or stalling the audio stream, removing the player and filling the disk
  (also while a segment is being finalised and state saved) each leave
  recoverable audio, an interrupted or flagged take, and a live alert.
- A player returning within the wait resumes into a new segment; one that does
  not return ends the take as interrupted.
- Moving the live stream to another, synthetic input that carries a distinct
  signal puts none of that signal in any master.
- Clipping below full scale, a dead channel, a quiet healthy channel, clipping
  during capture, failed calibration and a missing capture dependency each behave
  as the Recording section says.
- Tapes 2 to 4 are captured end to end under supervision.

**Phase 2**
- On tape 1's capture, proposed cuts fall within 5 seconds of the
  owner's accepted times (near 31:10 and 62:40) and remove no speech. `side-a.wav`
  is the 65:00 capture running past the repeat and `side-b.wav` its continuation,
  with about 0.6 s missing between them: import them as two segments with a gap.
- Each side's FLAC matches its sample range exactly; subtitles stay in step on
  both sides of the join.
- Hands-on time per tape is under 10 minutes including calibration and review,
  excluding listening.

**Phase 3**
- Automatic stopping: the silence and repeat rules cause zero early stops across
  internal blanks, repeated music, late play and quiet passages, and stop within
  5 minutes after a repeat begins. Needs a gap-free fixture with at least 10
  minutes of repeat; tape 1 has only 132 seconds before its gap. Stops that the
  Recording section requires (a full disk, a player that does not recover within
  the wait) are tested in phase 1 and are not early stops. Automatic stopping is
  not trusted until the owner has also checked splits and stops by hand on tapes
  2 to 4.
- Gap filling: against a human transcript of at least 10 minutes covering mixed
  languages, music and quiet speech, at least 80% of added lines are correct and
  none appear over music alone.
- WAV replacement: crash tests at every step.

## Later build options (not in this version)
- **Phone notifications via [ntfy](https://ntfy.sh/).** Off unless configured.
  Messages carry only the tape number and the problem, never audio, transcript
  text or card details. The server address and topic are private settings kept
  outside the repository. This is the one permitted outbound message besides
  `setup` downloads. The first version should keep alerting in one place so
  another channel can be added.

## Left to the builder
Language and libraries (suggested: Python with uv and pytest, test-first), module
layout, state and recovery formats, detection algorithms and thresholds not stated
above, terminal output, and the git repository setup in
`~/Documents/vibe-code/spool`.
