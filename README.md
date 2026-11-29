# Spool

A command-line workflow for digitising cassette tapes: record from a USB
cassette player, split the sides, export lossless and MP3 copies, and write
draft transcripts, all on your own computer.

**Status: design stage.** There is no working code here yet.

- [Design document](docs/superpowers/specs/2026-11-29-spool-design.md) (approved)

## Planned use

```
spool new 002       # label the tape
spool record 002    # check the level, then record
spool review 002    # confirm where each side starts and ends
spool process 002   # export and transcribe
spool status        # see every tape's progress
```

## Side detector

Proposes where an auto-reverse player switched sides in a long capture. It needs
Python 3.11 or later and `ffmpeg`, and it never cuts or changes audio.

```
uv run python -m spool.sides capture.wav --tape-minutes 60   # add --json for JSON
uv run pytest
```

Check every proposal by ear: see the
[side detector design](docs/superpowers/specs/2026-11-29-side-detector-design.md)
for how it scores and where it fails.

## Privacy

Recordings, transcripts and tape cards are personal material. They stay in a
library folder outside this repository and must never be committed.

## Licence

[GNU Affero General Public License v3.0](LICENSE).
