# Spool

A command-line workflow for digitising cassette tapes: record from a USB
cassette player, split the sides, export lossless and MP3 copies, and write
draft transcripts, all on your own computer.

**Status: early development, not ready for recording.** Phase 1 (supervised
capture and masters) is partly built: tapes can be created, listed and imported,
but Spool cannot record from a player yet. Nothing has been tried on real
hardware.

| Command | State |
|---|---|
| `spool new 002` | Works: creates the tape folder and its card |
| `spool import 002 first.wav second.wav` | Works: copies existing WAV captures in as a take; the originals are left unchanged |
| `spool status` | Works: lists every tape and recovers unfinished takes |
| `spool record 002` | Stops with `no capture backend yet` |
| `spool review 002`, `spool process 002` | Not built yet |

- [Design document](docs/superpowers/specs/2026-11-29-spool-design.md) (approved)

## Running it

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```
uv run spool new 002       # asks for the label and whether there are slides
uv run spool import 002 capture.wav
uv run spool status
uv run pytest
```

Tapes are kept in `~/Music/tapes`. To use another folder, set `SPOOL_LIBRARY`,
or `library` in `~/.config/spool/config.toml`.

When a take has several files, give them in order. `--gap` records the audio
missing at each join, in seconds or `unknown`: give one per join, or none.

## Side detector

Proposes where an auto-reverse player switched sides in a long capture. It needs
Python 3.12 or later and `ffmpeg`, and it never cuts or changes audio.

```
uv run python -m spool.sides capture.wav --tape-minutes 60   # add --json for JSON
```

Check every proposal by ear: see the
[side detector design](docs/superpowers/specs/2026-11-29-side-detector-design.md)
for how it scores and where it fails.

## Privacy

Recordings, transcripts and tape cards are personal material. They stay in a
library folder outside this repository and must never be committed.

## Licence

[GNU Affero General Public License v3.0](LICENSE).
