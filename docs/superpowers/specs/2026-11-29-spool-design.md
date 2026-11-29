# Spool: cassette recording workflow (design)

Date: 2026-11-29. Status: approved.

## Intent
A family has about 50 cassette tapes. Some accompany 35mm slides and will become
videos; others will live in a searchable family repository. Spool turns each tape
into a preserved master, listening copies and draft transcripts, with as little
hands-on time as possible. One person does all recording.

## Goals
- Per tape: label it, insert it, run a command, press play, walk away.
- One folder per tape that remembers progress; any step can be rerun after a
  failure or reboot.
- Preserve an untouched lossless stereo master of everything captured.
- Produce side A and side B (lossless), one MP3, and transcripts (SRT, VTT,
  LRC, text) with timestamps matching the MP3.

## Non-goals (this version)
- Making slide videos, detecting slide-change cues, or scanning slides.
- Publishing to any archive or website. How tapes join the family repository is
  undecided; Spool only has to keep text, timestamps and audio for later.
- A graphical interface; multiple users or players recording at once.
- Backups: the owner handles them.
- Correcting transcripts to publication quality.

## Anti-goals (failure even if it "works")
- Losing or altering captured audio.
- Silently producing a bad recording (clipped, silent, truncated, disconnected).
- Presenting guessed transcript text or guessed side splits as verified.
- Sending audio or transcripts off the machine.

## Approaches considered
| Approach | Trade-off |
|---|---|
| **One command-line tool with per-tape progress (chosen)** | Resumable; needs building and tests |
| Chain the prototype scripts | Fast; owner tracks progress and failures |
| Web interface | Friendlier; much more to build and maintain |

## Commands
| Command | Behaviour |
|---|---|
| `spool new 002` | Create the folder and card; prompt for the label and slides yes/no |
| `spool record 002` | Preflight, level calibration, record, monitor, stop |
| `spool review 002` | Propose side splits, play excerpts around each, accept or edit |
| `spool process 002` / `--all` | Export and transcribe reviewed tapes; suits overnight runs |
| `spool status` | Every tape, its step, warnings |
| `spool import 001 <files>` | Copy existing raw captures in as masters, then review and process as normal; earlier outputs are not adopted and originals are left untouched |

## Tape folder
Library root is configurable, default `~/Music/tapes`.

```
002/
  card.toml    hand-editable: number, label as written, title, date (may be
               approximate), people, places, languages, content
               (speech/music/mixed), tape length, slides yes/no, notes
  state        machine-owned progress; never mixed with the card
  master/      full capture(s), never modified
  audio/       side-a.flac, side-b.flac, 002.mp3
  text/        002.srt .vtt .lrc .txt, plus pre-gap-fill versions
  slides/      reserved for later
  logs/
```
Names should let a player pair the MP3 with its subtitles (same base name, same
folder or copied beside it).

## Recording
**Preflight:** player present; enough free disk (about 700 MB per hour of WAV);
no other recording running; refuse to overwrite.

**Calibration:** owner plays a loud passage from the first side. Set the input
volume so peaks land between -9 and -6 dBFS with no full-scale samples, then ask
for a rewind (extra headroom, because the unattended second side may
be louder). Gain stays fixed for the whole capture. If clipping occurs later,
keep recording, flag it, and let the owner re-record after review.

**Capture:** one continuous 48 kHz 16-bit stereo file. Keep the computer awake.
Recording starts before the owner presses play. Ctrl-C stops safely. The
terminal shows elapsed time and level.

**Alerts:** a sound and a desktop notification, plus a message in the terminal.
Phone notifications are a later option (below).

**Monitoring, alerting on:** clipping; file no longer growing; player
disconnected; long silence. A disconnect keeps what was captured, resumes by
itself into a further master file when the player returns, and flags the missing
stretch. Spool does not stitch sides from pieces: each side is one
cut from one master. For a damaged side the owner rewinds and records a new take;
earlier takes are kept and the owner picks the one to use.

**Stopping:**
1. The tape starts repeating (auto-reverse loops forever): compare the latest few
   minutes with the start of the recording.
2. Silence for 10 minutes, for players that stop at the end.
3. A hard cap from the tape length on the card (C60, C90, C120 or minutes): that
   length plus 15 minutes, or 135 minutes if unknown.

Stopping late is acceptable (extra audio is trimmed in review). Stopping early is
not, so detection must lean towards continuing.

## Review
Propose the start and end of each side from long quiet gaps and repeat matching.
Play a short excerpt around each proposed cut through the speakers, restoring the
previous mute and volume afterwards. Owner accepts or types a new time. Cuts are
generous: keeping extra silence beats losing audio. A tape may have one side, or
blank stretches inside a side. Review can be redone; sides are always cut from
the master without re-encoding.

## Processing
- Lossless FLAC per side from the master; verify decoded audio matches.
- MP3: high-pass 50 Hz, light noise reduction, mono, loudness -19 LUFS and true
  peak -1.5 dB per side, 2 s gap between sides, one 96 kbps file. Settings can be
  overridden per tape (for example stereo for music).
- Stereo masters stay, because slide tapes may carry cue signals. Whether they
  do, on which channel and in what form is unknown. This version processes slide
  tapes like any other; their handling is revisited after one is examined
 .
- Transcript: local speech model, English, Spanish and Italian kept as spoken,
  then a second pass over gaps. Recovered lines start with `~`; disagreements
  show `[unclear speech]`. Transcripts are labelled drafts. Hand edits are never
  overwritten without asking.

## Deleting
Nothing is deleted automatically. The WAV capture may be replaced by a lossless
FLAC master only after decoded audio is verified identical, and only when the
owner asks.

## Constraints and measured facts (from tape 1, one tape only)
- Laptop: Bazzite host; the prototype ran in a Fedora distrobox container with
  `ffmpeg` and `pactl`; RTX 4070 Laptop GPU, 8 GB. `systemd-inhibit` works via
  `distrobox-host-exec`. Where Spool itself runs is the builder's choice.
- Player: USB `2034:0105`, "Generic USB Microphone", PulseAudio source
  `alsa_input.usb-Generic_USB_Microphone_IM10000001-00.analog-stereo`. It has
  dropped off USB at least twice outside recording.
- Input volume 100% and 63% clipped; 50% peaked at -4.5 dBFS.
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
- Replaying tape 1's capture through split and repeat detection proposes cuts
  near 31:10 and 62:40 and would have stopped within a few minutes after the
  repeat began. Despite the names, `side-a.wav` is the 65:00 capture running past
  the repeat and `side-b.wav` is its continuation (about 0.6 s missing between
  them): treat them as one timeline.
- Tapes 2 to 4 complete end to end, owner checking splits and stop by hand,
  before unattended stopping is trusted.
- Hands-on time under 10 minutes per tape, excluding listening.

## Later build options (not in this version)
- **Phone notifications via [ntfy](https://ntfy.sh/).** Off unless configured.
  Messages carry only the tape number and the problem, never audio, transcript
  text or card details. The server address and topic are private settings kept
  outside the repository. This is the one permitted outbound
  message. The first version should keep alerting in one place so another channel
  can be added.

## Left to the builder
Language and libraries (suggested: Python with uv and pytest, test-first), module
layout, state format, detection algorithms and thresholds, terminal output, and
the git repository setup in `~/Documents/vibe-code/spool`.
