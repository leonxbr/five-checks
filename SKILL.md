---
name: five-checks
description: Five checks that find problems in a finished video that only exist in motion or sound - a camera flying through a wall for two frames, flicker, a camera move that starts too hard, wrong or missing spoken words, wrong loudness, black or frozen frames. Use after every render or export of a video, before you call it done, and whenever the user asks you to review, QA or approve a video file.
---

# five-checks

You cannot watch a video. A contact sheet with every 30th frame shows what the film
looks like, but not what happens between those frames, and nothing about the sound.
These checks turn motion and sound into strips of neighbouring frames, a table and
a few numbers. Run them on the **finished file** that will be uploaded, not on a
preview, the frames folder, or the mix before encoding.

## Run

```
python checks.py VIDEO --script script.txt --out report
```

Runs all five and writes `report/REPORT.md` plus the images. `--script` is a text
file with the words that should be spoken; without it check 4 is skipped. Needs
Python 3.9+, numpy and ffmpeg/ffprobe on PATH. One check alone, and its options:
`python checks.py flythrough|strip|cuts|listen|loud VIDEO`, `... <check> --help`.

Exit code 0: nothing measured failed. 1: a measured check failed. 2: could not run
(the message says why). Status per check: **PASS / FAIL** = measured against a
limit. **LOOK** = the tool cannot judge it; open the images or read the list. A
LOOK you did not look at is an unchecked film. **SKIPPED** = did not run.

## 1 flythrough - a few wrong frames

ffmpeg's scene detection at a sensitive threshold (0.1). Every hit gets a strip: 2
frames before, the hit, 2 frames after, each tile labelled with frame number and
time, hit frames marked red. Hits at most 3 frames apart share one strip.

Open **every** strip with your image reader. You are looking for frames that do not
belong: the inside of a wall or an object, a flat colour, a frame from another
scene, geometry cut open by the camera's near plane.

- One red frame, a new picture from there on: a normal cut. Fine if intended.
- One red frame that differs from **both** neighbours: a single wrong frame.
- "2 jumps within N frames" (in, then out again): the typical trace of a
  fly-through or a flash of several frames. Look at these first.
- A long run of red frames: fast motion (whip pan, fast zoom). Motion or glitch?

Fix: move the camera path or the object, shorten the move, or cut around it. Too
many hits to look at: raise `--fly-threshold` (0.15), and say so in your report.

## 2 strip - flicker

No single still shows flicker, and statistics are bad at it. So this check only
exports strips of 6 consecutive frames at 12 evenly spread positions. Compare
neighbours: a shadow, texture, edge or light that changes from one tile to the next
and back, noise that dances, lines that crawl, a thing that exists in one frame.

- `--at 12.5,3:07.4` adds strips at times you choose: every spot that check 1 or 3
  pointed at, and scenes with fine patterns, thin lines, glass, lights or shadows.
- `--crop x:y:w:h` shows only that part of the picture, enlarged. A whole frame in
  a strip is small; crop to the region you doubt.
- `--count 30` gives more positions, `--frames 8` longer strips.

Twelve strips are a sample, not proof. Say which scenes you looked at.

## 3 cuts - hard cut or a move that starts too hard

For every scene-detection hit at 0.25 the tool takes the frame-to-frame difference
(mean absolute difference of a small grey copy, in % of full scale) at the hit and
compares it with the median of the 4 frames before and of the 4 frames after:

- **cut** - quiet before, one spike, quiet after. A real hard cut.
- **harsh move** - quiet before, a jump, and it stays high (after is at least 35 %
  of the peak). Something starts at full speed without easing in: a camera move,
  a zoom, or an animation that pops in right on a cut.
- **busy** - already moving before the jump (before is at least 35 % of the peak).
  The tool cannot tell; look at it.

This is a heuristic with fixed numbers, not a verdict. It errs both ways: a cut
into a moving shot can be called "harsh move", and a soft cut between two similar
pictures never reaches 0.25 and is not listed (check 1 still shows it;
`--cut-threshold 0.1` classifies weaker events too). For every "harsh move", "busy"
and row with a note, run `strip --at <time>` and look. `cuts_curves.png` plots the
curve around each hit; without matplotlib you get `cuts_curves.csv` only.
Fix a harsh move with an ease-in, or start the move a few frames before the cut.

## 4 listen - is the script really in the audio

Transcribes the finished audio with faster-whisper (model "small", CPU is fine) and
aligns it with the script, word by word, in order. Result: the share of script
words found (pass mark 97 %) and a list of missing, different and extra words.

- Read the list even on PASS. One missing "not" passes at 99 % and still ruins the
  sentence.
- "different" is often only spelling: numbers ("1973" / "nineteen seventy-three"),
  names, hyphens. Decide per line: spoken wrongly, or only written differently?
- "missing" at the very end usually means the audio is cut off. In the middle: a
  dropped line, or music and effects too loud over the voice.
- The tool never downloads the model itself. Model not on the computer: the check
  is skipped; run once with `--download-model` or pass a folder with `--model`.
  faster-whisper not installed: it prints the pip command, the other checks run.

## 5 loud - loudness, peak, black, frozen

Measured on the finished file: integrated loudness (target -14 LUFS, +/- 0.5),
true peak (at most -1.0 dBTP), black frames (any, even one), frozen picture (1 s or
longer). Loudness and peak give PASS or FAIL. Black and frozen give LOOK, because
a fade or a held title card can be intended; check each listed time.

Why the finished file: lossy audio encoding (AAC, Opus, MP3) changes the waveform
and can raise the true peak. A mix limited to exactly -1.0 dBTP as WAV can come out
of the encoder several tenths of a dB higher, and fail. So measure after encoding;
if it fails, lower the limiter ceiling in the mix (to -1.5 or -2.0 dBTP) and export
again. Other targets: `--target -16`, `--target -23 --tolerance 1`, `--max-peak -2`.

## What to report, and limits

Per check: the status, the numbers, which images you actually opened, what you saw,
what you changed. Never write "all checks passed" while a LOOK is unopened. After a
fix, render again and run all five again; a fix for one check can break another.

The checks find candidates; they do not prove a film is free of errors. Check 2
assumes a constant frame rate. The tool only reads the video and writes only into
the report folder (a new run replaces its own strips there). No network, no telemetry.
