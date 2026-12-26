# five-checks

Five checks that let an AI coding agent find problems in a finished video that only
exist in motion or sound, without watching it. Free, MIT, one Python file.

| # | Check | Finds |
|---|---|---|
| 1 | `flythrough` | a camera that flies through a wall or object for 1-3 frames |
| 2 | `strip` | flicker: strips of 6 consecutive frames to compare |
| 3 | `cuts` | hard cuts versus camera moves that start too hard |
| 4 | `listen` | spoken words that are missing or differ from the script |
| 5 | `loud` | loudness (LUFS), true peak, black frames, frozen picture |

## Install

You need Python 3.9 or newer, ffmpeg (with ffprobe) on your PATH, and numpy:

```
python -m pip install numpy
python -m pip install matplotlib faster-whisper   # optional: plot for check 3, check 4
```

Claude Code: copy this folder to `.claude/skills/five-checks/` and ask for the checks.

## Use

```
python checks.py my_video.mp4 --script script.txt --out report
```

Open `report/REPORT.md`. PASS and FAIL are measured; LOOK means open the images,
only eyes can judge that. One check: `python checks.py loud my_video.mp4`. Options:
`python checks.py all --help`. `SKILL.md` explains how to read every result.

## Good to know

- Written for Windows, macOS and Linux; tested on Windows 11 (Python 3.10, ffmpeg 9).
- Works offline, sends nothing anywhere, writes only into the report folder.
- Check 4 never downloads its speech model on its own: add `--download-model` once.
- The checks find candidates; they do not prove a film is free of errors.
