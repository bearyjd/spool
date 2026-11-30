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
- One switch back, from the end of side B to side A, had **no quiet gap at all**.
  It showed only as the left/right balance returning to normal.
- A mostly blank tape gave an hour of hiss at about -64 dB with a periodic click
  roughly every 6 s. This must not read as a series of switches.

## Input
The input must be a WAV file; the format is never guessed.

If bytes follow the claimed audio and they are not accounted for (below), the
header may be stale (a capture cut short or still being written). The whole file
is then analysed, and a warning gives the claimed length and the number of bytes
after it, and says they may not be audio: they could as well be a damaged
trailer. The RIFF size is not trusted to decide this, since a header updated now
and then during capture can agree with itself and still be stale. A candidate is
marked (`depends_on_unclaimed_bytes`, and a +0.00 reason) when analysing only
the whole blocks inside the claimed length would not give exactly the same
candidate. The mark does not change its score or rank.

These are accounted for, and are not read as audio: whole chunks; at most 4096
zero bytes of padding; a final 128-byte block starting `TAG`; and fewer than 8
spare bytes. Padding and the `TAG` block may follow whole chunks, and the block
may follow padding. A longer run of zeros could be silent audio, so it counts as
unaccounted. A header claiming no audio was never finished, so neither padding
nor a tag is allowed for it.

If the header states no byte rate, the check derives it from the sample rate
times the block align. With both zero the header cannot be checked, and a warning
says that audio may be left out, even if the file turns out to be whole.

If the header claims more than the file
holds, what is there is analysed and a warning gives both lengths and says the
capture may be cut off or unfinalised, so a partial analysis is not presented as
complete. A whole file whose header holds a placeholder length gets the same
warning.

Errors ffmpeg reports while still succeeding become warnings. The report gives
the analysed duration, to the nearest 0.25 s block. The command prints the
warnings and `analyse` returns them; `detect_sides`, which returns only the
candidates, issues each as a Python warning.

## Method
ffmpeg high-passes at 20 Hz and reports RMS and peak per channel for each
0.25 s block. Its output is streamed.

- A block is **quiet** when both channels are below -45 dB RMS.
- **Programme** is audio above that level for more than 1 s without a break.
  Shorter bursts are transients and may sit inside a gap.
- A **thump** is programme shorter than 3 s with at least 2 s of unbroken quiet
  on each side. It does not end a quiet stretch, though it still counts towards
  the programme requirement.
- A **candidate** is a stretch between programme, thumps included, that:
  - lasts 4 to 30 s (longer is blank tape);
  - holds at most 2 thumps;
  - has at least one unbroken quiet stretch of 1.5 s;
  - is above the quiet level for at most 35 % of its length;
  - has at least 10 s of programme in the 30 s before it.
- A quiet stretch touching the start or end of the file is never a candidate.

## Score
The score is a sum of fixed weights limited to 0 to 1. It orders proposals; it
is not a calibrated probability. Every proposal lists its reasons, each with
the points it added or took away.

| Evidence | Points |
|----------|--------|
| Candidate rules met | +0.30 |
| Gap 5 to 15 s, or another allowed length | +0.20, or +0.05 |
| 10 s of programme in the 30 s after | +0.10 |
| 1 to 8 transients (loud blocks, or peaks 12 dB above the gap's median peak and at least -40 dBFS) | +0.10 |
| Left/right balance changes by 4 dB or more (median over up to 60 s each side, needing 5 s of programme on both) | +0.10 |
| More than 25 % of the gap above the quiet level | -0.10 |
| Timing, only with `--tape-minutes` | -0.15 to +0.20 |

**Timing.** One side is N/2 minutes, with N from 1 to 600. The capture may start
anywhere on the tape, with the player looping through both sides, so each
candidate gap is judged by its distance to a reference:

- the first sustained programme, only if it is before the gap, measured to the
  gap's start. It is the first programme with 10 s of programme in the 30 s
  starting there, passing over any run under 3 s that is followed by 2 s of
  quiet. This is the useful reference when recording starts at the beginning of
  a side, just before play is pressed. The report prints that time.
- every other candidate gap, earlier or later, measured between the two gap
  starts.

A distance fits fully if it is between 0.98 and 1.09 times 1, 2, 3 or 4 sides.
The fit falls to zero over a further 5 % of one side. The candidate takes its
best fit over all references; on equal fit the programme start is preferred,
then the earliest other gap. The reason names the reference used. With at least
one other candidate gap, the points run from -0.15 (no fit) to +0.20 (full fit).
With none, spacing cannot be compared and the capture's starting point on the
tape is unknown, so timing may add points but never takes any away; when it adds
nothing, a +0.00 reason says there is no other switch to compare with. Timing
changes the ranking and never removes a proposal.

## Cuts
Both sides keep the whole gap: the previous side is suggested to end where the
gap ends, and the next to start where the gap begins. The two overlap. Extra
quiet is preferred to lost audio.

## Limits
- **Some switches leave no gap.** On a real tape one switch back (end of side B
  to side A) showed only as the balance returning to normal. The gap cue alone
  misses such switches, so finding no proposal does not mean there was no switch.
- Thresholds come from three tapes on one player, partly from judgement (the
  1.5 s, 35 %, 25 %, 3 s and 2 s thump values, the cap of 2, 10-in-30 s and all
  weights). Tests use synthetic audio only; the detector has not been scored
  against real captures.
- A switch next to a blank side or blank tail merges into a stretch longer than
  30 s and is not reported. Nothing is proposed rather than a guess. A thump
  followed by long quiet can lengthen a real switch gap past 30 s the same way.
- A quiet passage of 4 to 30 s on the tape itself looks the same as a switch.
- Speech can look like a switch: one or two phrases under 3 s between pauses of
  2 s or more, or isolated words between pauses of 1.5 s or more. Three or more
  such phrases next to a real switch hide it.
- A programme that ends in 4 to 30 s of quiet, then a noise of 3 s or more, then
  blank tape gives one low-scoring proposal.
- Repeated noises that do not qualify as thumps and total 10 s or more in 30 s
  count as programme, so a blank tape that noisy could produce proposals.
- A noise of 3 s or more, or one less than 2 s from other audio, still splits a
  switch gap. A gap with so many blips that no 1.5 s stretch stays quiet is
  missed.
- A noise of 3 s or more before play can become the timing start if programme
  follows within its 30 s window.
- Quiet programme or loud hiss around -45 dB defeats the fixed threshold.
- Ordinary quiet passages can be spaced like sides by chance and earn timing
  points, more so with many candidates: one fitting reference is enough, and
  every candidate gap is a reference, true switch or not.
- A capture with a single switch gets no timing help from spacing: only a fit to
  the programme start, or a chance fit to a false gap, adds points. Alone it is
  never penalised, but beside false gaps that it does not fit it is.
- In a capture starting mid-side, a false gap about a whole number of sides after
  the programme start can still earn points.
- The header check covers ordinary RIFF WAV. RF64 files are left to ffmpeg.
- The side detector does not check a header whose byte rate is zero and cannot
  be derived. With the byte rate and block align both zero and a stale length
  above zero, the ffmpeg tried here analysed only the claimed audio; the
  detector warns but cannot say how much was left out. `spool import` checks such
  a file at the rate of the layout it accepts, so it still refuses one with
  unaccounted bytes after the claimed audio.
- A stale header whose unclaimed part passes for chunks, padding, a tag or spare
  bytes is taken as sound, and that part is not analysed.
- Damaged trailing data can be analysed as audio, and so produce a candidate. It
  is marked, not removed.

## Candidate next step
Detect a lasting change in left/right balance without a gap, to find the
switches the gap cue misses. It is not implemented, and needs measurements from
more tapes first: programme itself can shift the balance.
