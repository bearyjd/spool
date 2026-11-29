# Side detector

Proposes where an auto-reverse player switched sides in one long capture
(48 kHz, 16-bit, stereo). It reads the file and prints proposals. It never cuts
or changes audio.

## Relation to the main design
It is one source of side-split proposals for review in the
[Spool design](2026-11-29-spool-design.md). The owner accepts or edits each
proposal. It never stops a recording and never cuts on its own. Repeat
detection and stop rules are separate and not covered here.

## The cue
Switching direction leaves a quiet gap of a few seconds, often with short
mechanical noises, and the left/right balance may differ on the new side. The
player loops A, B, A, ...

## Measured facts
Three tapes on one player, levels after a roughly 20 Hz high-pass.

| Switch | Quiet gap | Inside the gap |
|--------|-----------|----------------|
| 1 | about 6 s, below -45 dB RMS | one very short blip |
| 2 | about 12 s | several blips of 0.4 s or less |
| 3 (C60) | 12.0 s at about -60 dB | two transients, peaks about -18 and -21 dBFS in 0.25 s blocks, one lifting block RMS to about -55; floor peaks about -48 |

- After switch 3 one channel sat 10 to 15 dB below the other; before it, 2 dB.
- On a C60, sides ran about 31 to 32.5 minutes.
- A mostly blank tape gave an hour of hiss at about -64 dB with a periodic click
  roughly every 6 s. This must not read as a series of switches.

## Method
ffmpeg high-passes at 20 Hz and reports RMS and peak per channel for each
0.25 s block. Its output is streamed.

- A block is **quiet** when both channels are below -45 dB RMS.
- **Programme** is audio above that level for more than 1 s without a break.
  Shorter bursts are transients and may sit inside a gap.
- A **candidate** is a stretch between programme that:
  - lasts 4 to 30 s (longer is blank tape);
  - has at least one unbroken quiet stretch of 1.5 s;
  - is above the quiet level for at most 35 % of its length;
  - has at least 10 s of programme in the 30 s before it.
- A quiet stretch touching the start or end of the file is never a candidate.

## Score
The score is a sum of fixed weights limited to 0 to 1. It orders proposals; it
is not a calibrated probability. Every proposal lists its reasons.

| Evidence | Points |
|----------|--------|
| Candidate rules met | +0.30 |
| Gap 5 to 15 s, or another allowed length | +0.20, or +0.05 |
| 10 s of programme in the 30 s after | +0.10 |
| 1 to 8 transients (loud blocks, or peaks 12 dB above the gap's median peak and at least -40 dBFS) | +0.10 |
| Left/right balance changes by 4 dB or more (median over up to 60 s each side, needing 5 s of programme on both) | +0.10 |
| More than 25 % of the gap above the quiet level | -0.10 |
| Timing, only with `--tape-minutes` | -0.15 to +0.20 |

**Timing.** One side is N/2 minutes. Time is counted from the first programme in
the file, because recording starts before play is pressed. A gap fits fully if
it starts between 0.98 and 1.09 times 1, 2, 3 or 4 sides. The fit falls to zero
over a further 5 % of one side. Timing changes the ranking and never removes a
proposal.

## Cuts
Both sides keep the whole gap: the previous side is suggested to end where the
gap ends, and the next to start where the gap begins. The two overlap. Extra
quiet is preferred to lost audio.

## Limits
- Thresholds come from three tapes on one player, partly from judgement (the
  1.5 s, 35 %, 25 %, 10-in-30 s values and all weights). Tests use synthetic
  audio only; the detector has not been scored against real captures.
- A switch next to a blank side or blank tail merges into a stretch longer than
  30 s and is not reported. Nothing is proposed rather than a guess.
- A quiet passage of 4 to 30 s on the tape itself looks the same as a switch.
  So do isolated short words separated by pauses of 1.5 s or more.
- A programme that ends in 4 to 30 s of quiet, then a noise over 1 s, then blank
  tape gives one low-scoring proposal.
- Repeated noises that total 10 s or more in 30 s count as programme, so a blank
  tape that noisy could produce proposals.
- A gap with so many blips that no 1.5 s stretch stays quiet is missed.
- Quiet programme or loud hiss around -45 dB defeats the fixed threshold.
- Timing assumes the capture starts at the beginning of a side.
