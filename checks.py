#!/usr/bin/env python3
"""five-checks: find problems in a finished video that only exist in motion or sound.

  1 flythrough  sensitive scene detection + a strip of the frames around every hit
  2 strip       strips of consecutive frames, to look for flicker
  3 cuts        tells hard cuts from camera moves that start too hard
  4 listen      transcribes the audio and compares it with the script
  5 loud        loudness, true peak, black frames, frozen picture

Usage:
  python checks.py VIDEO [--script script.txt] [--out report_dir]    (all five)
  python checks.py flythrough|strip|cuts|listen|loud VIDEO [options]

Needs Python 3.9+, numpy, and ffmpeg/ffprobe on PATH. matplotlib is optional
(plot for check 3), faster-whisper is optional (check 4).
Exit codes: 0 = nothing failed, 1 = a measured check failed, 2 = could not run.
MIT License. No network access, no telemetry.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

__version__ = "1.0.0"

COMMANDS = ("all", "flythrough", "strip", "cuts", "listen", "loud")
PASS, FAIL, LOOK, SKIP = "PASS", "FAIL", "LOOK", "SKIPPED"
PAD = 6            # gap between tiles in a strip, pixels
MAX_TILES = 15     # most frames check 1 puts into one strip image
GROUP_GAP = 3      # hits at most this many frames apart share one strip
WINDOW = 4         # frames before/after a hit that check 3 compares
LOW = 0.35         # "low" = below this share of the peak (check 3)
CURVE = (-8, 12)   # frames around a hit that go into the plot / CSV


class CheckError(Exception):
    """A problem the user can fix (missing tool, unreadable file, bad option)."""


# ----------------------------------------------------------------- helpers

def say(msg=""):
    print(msg, flush=True)


def note(msg):
    print(msg, file=sys.stderr, flush=True)


def run(cmd, data=None):
    """Run a command, return (returncode, stdout bytes, stderr text)."""
    try:
        p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        raise CheckError("'%s' was not found. Install ffmpeg (it brings ffprobe) and put it on PATH." % cmd[0])
    return p.returncode, p.stdout, p.stderr.decode("utf-8", "replace")


def need_tools():
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise CheckError("%s not found on PATH. Install ffmpeg from https://ffmpeg.org/download.html "
                         "(package managers: 'winget install ffmpeg', 'brew install ffmpeg', "
                         "'apt install ffmpeg') and open a new terminal." % " and ".join(missing))


def need_numpy():
    try:
        import numpy
    except ImportError:
        raise CheckError("numpy is required for this check. Install it with:  python -m pip install numpy")
    return numpy


def count_of(n, word):
    """1 hit, 2 hits, 1 stretch, 2 stretches."""
    return "%d %s%s" % (n, word, "" if n == 1 else "es" if word.endswith("ch") else "s")


def fmt_t(t):
    """Seconds -> m:ss.ss"""
    return "%d:%05.2f" % (int(t // 60), t % 60)


def parse_time(text):
    """'12.5' or '3:07.4' or '1:02:03' -> seconds."""
    try:
        total = 0.0
        for part in text.strip().split(":"):
            total = total * 60 + float(part)
        return total
    except ValueError:
        raise CheckError("cannot read the time '%s' (use seconds like 12.5 or m:ss like 3:07.4)" % text)


def probe(video):
    video = Path(video)
    if not video.is_file():
        raise CheckError("video not found: %s" % video)
    rc, out, err = run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate,"
                        "nb_frames,duration:stream_tags=rotate:stream_side_data=rotation",
                        "-of", "json", str(video)])
    if rc != 0:
        raise CheckError("ffprobe cannot read %s:\n%s" % (video, err.strip()[-400:]))
    data = json.loads(out.decode("utf-8", "replace") or "{}")
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    info = {"path": video, "has_video": v is not None,
            "has_audio": any(s.get("codec_type") == "audio" for s in streams)}
    try:
        info["duration"] = float(data.get("format", {}).get("duration") or 0)
    except ValueError:
        info["duration"] = 0.0
    if v:
        fps = 0.0
        for key in ("avg_frame_rate", "r_frame_rate"):
            num, _, den = str(v.get(key, "0/0")).partition("/")
            try:
                fps = float(num) / float(den or 1)
            except (ValueError, ZeroDivisionError):
                fps = 0.0
            if fps > 0:
                break
        w, h = int(v.get("width", 0)), int(v.get("height", 0))
        rot = str(v.get("tags", {}).get("rotate", "0"))
        for sd in v.get("side_data_list", []):
            rot = str(sd.get("rotation", rot))
        try:
            if abs(int(float(rot))) % 180 == 90:
                w, h = h, w
        except ValueError:
            pass
        try:
            frames = int(v.get("nb_frames"))
        except (TypeError, ValueError):
            frames = int(round(info["duration"] * fps))
        info.update(width=w, height=h, fps=fps or 25.0, frames=frames)
    return info


def need_video(info):
    if not info["has_video"]:
        raise CheckError("%s has no video stream" % info["path"])


_PASSTHROUGH = None


def passthrough():
    """Flag that stops ffmpeg from duplicating or dropping frames (name differs by version)."""
    global _PASSTHROUGH
    if _PASSTHROUGH is None:
        rc, _, _ = run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=16x16:d=0.1",
                        "-fps_mode", "passthrough", "-f", "null", "-"])
        _PASSTHROUGH = ["-fps_mode", "passthrough"] if rc == 0 else ["-vsync", "0"]
    return _PASSTHROUGH


_SCENE_CACHE = {}


def scene_scores(info):
    """ffmpeg's own scene score for every frame -> (times, scores)."""
    key = str(info["path"])
    if key not in _SCENE_CACHE:
        note("  reading scene scores ...")
        rc, out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error", "-i", key,
                            "-map", "0:v:0", "-an", "-sn", "-dn",
                            "-vf", "select='gte(scene,0)',metadata=print:file=-",
                            *passthrough(), "-f", "null", "-"])
        if rc != 0:
            raise CheckError("ffmpeg failed during scene detection:\n" + err.strip()[-600:])
        times, scores = [], []
        for line in out.decode("utf-8", "replace").splitlines():
            m = re.search(r"pts_time:([-\d.]+)", line)
            if m:
                times.append(float(m.group(1)))
                scores.append(0.0)
                continue
            m = re.search(r"lavfi\.scene_score=([-\d.]+)", line)
            if m and scores:
                scores[-1] = float(m.group(1))
        if not times:
            raise CheckError("ffmpeg returned no frames for %s" % key)
        _SCENE_CACHE[key] = (times, scores)
    return _SCENE_CACHE[key]


def frame_diffs(info):
    """Mean absolute difference to the previous frame, in % of full scale (small gray copy)."""
    np = need_numpy()
    w, h = info["width"], info["height"]
    sw, sh = (160, max(2, round(160 * h / w / 2) * 2)) if w >= h else (max(2, round(160 * w / h / 2) * 2), 160)
    note("  measuring frame-to-frame difference ...")
    try:
        proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error",
                                 "-i", str(info["path"]), "-map", "0:v:0", "-an", "-sn", "-dn",
                                 "-vf", "scale=%d:%d:flags=area,format=gray" % (sw, sh),
                                 *passthrough(), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        raise CheckError("'ffmpeg' was not found on PATH.")
    errs = []
    drain = threading.Thread(target=lambda: errs.append(proc.stderr.read()), daemon=True)
    drain.start()
    size, prev, diffs = sw * sh, None, []
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        cur = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
        diffs.append(0.0 if prev is None else float(np.abs(cur - prev).mean()) * 100.0 / 255.0)
        prev = cur
    proc.wait()
    drain.join(timeout=5)
    if proc.returncode != 0 and not diffs:
        raise CheckError("ffmpeg could not decode the video:\n" +
                         (errs[0].decode("utf-8", "replace")[-600:] if errs else ""))
    return diffs


# ------------------------------------------------------------ strip images

_FONT = {
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 01100 01100", ":": "00000 01100 01100 00000 01100 01100 00000",
    "f": "00110 01001 01000 11100 01000 01000 01000", "s": "00000 00000 01111 10000 01110 00001 11110",
    " ": "00000 00000 00000 00000 00000 00000 00000",
}


def tile_size(src_w, src_h, tiles, total_w):
    """Size of one tile so that `tiles` of them fill `total_w`; returns (w, h, upscaled)."""
    tw = (total_w - PAD * (tiles - 1)) // tiles
    tw = max(16, min(tw, src_w * 4))
    tw -= tw % 2
    th = max(2, int(round(tw * src_h / float(src_w) / 2)) * 2)
    return tw, th, tw > src_w


def grab_frames(info, seek, count, tw, th, crop=None, upscaled=False):
    """`count` consecutive frames starting at the first frame at or after `seek` seconds."""
    np = need_numpy()
    vf = []
    if crop:
        vf.append("crop=%d:%d:%d:%d" % (crop[2], crop[3], crop[0], crop[1]))
    vf.append("scale=%d:%d:flags=%s" % (tw, th, "neighbor" if upscaled else "bicubic"))
    rc, out, err = run(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error",
                        "-ss", "%.6f" % max(0.0, seek), "-i", str(info["path"]),
                        "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", str(count),
                        "-vf", ",".join(vf), *passthrough(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    got = len(out) // (tw * th * 3)
    if rc != 0 and got == 0:
        raise CheckError("ffmpeg could not read frames at %.2f s:\n%s" % (seek, err.strip()[-400:]))
    return np.frombuffer(out[:got * tw * th * 3], dtype=np.uint8).reshape(got, th, tw, 3)


def draw_text(np, canvas, x, y, text, scale):
    for ch in text:
        rows = _FONT.get(ch, _FONT[" "]).split()
        glyph = np.array([[c == "1" for c in row] for row in rows], dtype=bool)
        glyph = np.kron(glyph, np.ones((scale, scale), dtype=bool))
        gh, gw = glyph.shape
        if x + gw > canvas.shape[1] or y + gh > canvas.shape[0]:
            break
        canvas[y:y + gh, x:x + gw][glyph] = 255
        x += 6 * scale


def grid_cols(src_w, src_h, count, total_w):
    """Tiles per row: one row while tiles stay readable, otherwise wrap into even rows."""
    smallest = max(180, int(200.0 * src_w / src_h))
    per_row = max(1, (total_w + PAD) // (smallest + PAD))
    rows = int(math.ceil(count / float(per_row)))
    return int(math.ceil(count / float(rows)))


def write_strip(path, frames, labels, marked, cols=None):
    """Frames side by side (wrapping after `cols`); label band per tile, red bars on marked tiles."""
    np = need_numpy()
    count, th, tw, _ = frames.shape
    cols = min(cols or count, count)
    longest = max(len(l) for l in labels)
    scale = next((s for s in (3, 2, 1) if longest * 6 * s <= tw - 8), 1)
    top, band = 8, 7 * scale + 10
    cell = top + th + band
    rows = int(math.ceil(count / float(cols)))
    height, width = rows * cell + (rows - 1) * PAD, cols * tw + (cols - 1) * PAD
    canvas = np.full((height + height % 2, width + width % 2, 3), 40, dtype=np.uint8)
    for i in range(count):
        x, y = (i % cols) * (tw + PAD), (i // cols) * (cell + PAD)
        colour = (215, 30, 30) if marked[i] else (0, 0, 0)
        canvas[y:y + top, x:x + tw] = colour
        canvas[y + top:y + top + th, x:x + tw] = frames[i]
        canvas[y + top + th:y + cell, x:x + tw] = colour
        draw_text(np, canvas, x + 5, y + top + th + 5, labels[i], scale)
    rc, _, err = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                      "-pix_fmt", "rgb24", "-s", "%dx%d" % (canvas.shape[1], canvas.shape[0]),
                      "-i", "-", "-frames:v", "1", "-update", "1", "-q:v", "3", str(path)],
                     data=canvas.tobytes())
    if rc != 0:
        raise CheckError("ffmpeg could not write %s:\n%s" % (path, err.strip()[-300:]))


def clean(folder, pattern):
    """Create `folder` and remove this tool's own images from an earlier run."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(pattern):
        old.unlink()


def in_parallel(jobs):
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as pool:
        return list(pool.map(lambda job: job(), jobs))


def md_table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def text_table(head, rows):
    cols = [head] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cols) for i in range(len(head))]
    return ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in cols]


# ------------------------------------------------------ check 1: flythrough

def check_flythrough(info, out, threshold=0.1, max_strips=150, width=1920, cut_rows=None):
    need_video(info)
    times, scores = scene_scores(info)
    hits = [i for i, s in enumerate(scores) if s > threshold]
    groups = []
    for i in hits:
        if groups and i - groups[-1][-1] <= GROUP_GAP:
            groups[-1].append(i)
        else:
            groups.append([i])
    folder = out / "flythrough"
    clean(folder, "fly_*.jpg")
    classes = {r["frame"]: r["class"] for r in (cut_rows or [])}
    last = len(times) - 1
    rows, jobs, images = [], [], []
    for n, g in enumerate(groups, 1):
        a, b = max(0, g[0] - 2), min(last, g[-1] + 2)
        cut_short = b - a + 1 > MAX_TILES
        if cut_short:
            b = a + MAX_TILES - 1
        remark = []
        if len(g) > 1:
            remark.append("%d jumps within %d frames" % (len(g), g[-1] - g[0] + 1))
        if cut_short:
            remark.append("long run, strip shows frames %d-%d only" % (a, b))
        if cut_rows is not None:
            remark.append("check 3: " + ", ".join(sorted({classes.get(i, "below cut threshold") for i in g})))
        name = ""
        if n <= max_strips:
            name = "fly_%03d_%08.2fs_f%d.jpg" % (n, times[g[0]], g[0])
            images.append("flythrough/" + name)

            def job(a=a, b=b, g=g, name=name):
                cols = grid_cols(info["width"], info["height"], b - a + 1, width)
                tw, th, up = tile_size(info["width"], info["height"], cols, width)
                seek = times[a] - 0.5 * (times[a] - times[a - 1]) if a > 0 else 0.0
                frames = grab_frames(info, seek, b - a + 1, tw, th, upscaled=up)
                idx = list(range(a, a + len(frames)))
                write_strip(folder / name, frames, ["f%d %.2fs" % (i, times[i]) for i in idx],
                            [i in g for i in idx], cols)
            jobs.append(job)
        rows.append([n, fmt_t(times[g[0]]), "%d" % g[0] if len(g) == 1 else "%d-%d" % (g[0], g[-1]),
                     "%.3f" % max(scores[i] for i in g), "; ".join(remark) or "-", name or "(not exported)"])
    if jobs:
        note("  writing %d strips ..." % len(jobs))
        in_parallel(jobs)
    pairs = sum(1 for g in groups if len(g) > 1)
    summary = "%s above %.2f in %s (%d with several jumps close together), %s in %s" % (
        count_of(len(hits), "hit"), threshold, count_of(len(groups), "group"), pairs,
        count_of(len(jobs), "strip"), folder.name + "/")
    head = ["#", "time", "frame", "max score", "remark", "strip"]
    lines = ["Scene score above %.2f. Hits at most %d frames apart form one group. Red bars mark the hit "
             "frames; each strip starts 2 frames before the first hit and ends 2 frames after the last "
             "(at most %d frames)." % (threshold, GROUP_GAP, MAX_TILES), ""]
    if len(groups) > max_strips:
        lines += ["**Only the first %d of %d groups were exported** (raise --max-strips or the threshold)."
                  % (max_strips, len(groups)), ""]
    lines += md_table(head, rows) if rows else ["No hits."]
    say("flythrough: " + summary)
    for line in text_table(head, rows) if rows else []:
        say("  " + line)
    return {"name": "1 flythrough", "status": LOOK if hits else PASS, "summary": summary,
            "lines": lines, "images": images, "hits": len(hits), "groups": len(groups)}


# ----------------------------------------------------------- check 2: strip

def parse_crop(text, info):
    try:
        x, y, w, h = (int(v) for v in text.split(":"))
    except ValueError:
        raise CheckError("--crop wants x:y:w:h in pixels, for example 400:200:640:360")
    if w < 2 or h < 2 or x < 0 or y < 0 or x + w > info["width"] or y + h > info["height"]:
        raise CheckError("--crop %s does not fit inside the %dx%d picture" % (text, info["width"], info["height"]))
    return x, y, w, h


def check_strip(info, out, count=12, at=None, crop=None, frames=6, width=1920):
    need_video(info)
    fps, total = info["fps"], max(1, info["frames"])
    box = parse_crop(crop, info) if crop else None
    src_w, src_h = (box[2], box[3]) if box else (info["width"], info["height"])
    spots = [("even", info["duration"] * (i + 0.5) / count) for i in range(max(0, count))]
    spots += [("at", parse_time(t)) for t in (at.split(",") if at else []) if t.strip()]
    folder = out / "strip"
    clean(folder, "strip_*.jpg")
    tw, th, up = tile_size(src_w, src_h, frames, width)
    rows, jobs, images = [], [], []
    for n, (kind, t) in enumerate(spots, 1):
        start = min(max(0, int(round(t * fps))), max(0, total - frames))
        name = "strip_%03d_%08.2fs_f%d.jpg" % (n, start / fps, start)
        images.append("strip/" + name)
        rows.append([n, fmt_t(start / fps), "%d-%d" % (start, start + frames - 1),
                     "requested" if kind == "at" else "even spread", name])

        def job(start=start, name=name):
            got = grab_frames(info, (start - 0.5) / fps, frames, tw, th, crop=box, upscaled=up)
            if len(got) == 0:
                return
            write_strip(folder / name, got, ["f%d %.2fs" % (start + i, (start + i) / fps) for i in range(len(got))],
                        [False] * len(got))
        jobs.append(job)
    note("  writing %d strips ..." % len(jobs))
    in_parallel(jobs)
    summary = "%s of %d consecutive frames in %s%s" % (
        count_of(len(jobs), "strip"), frames, folder.name + "/", " (crop %s)" % crop if crop else "")
    head = ["#", "time", "frames", "why", "strip"]
    say("strip: " + summary)
    for line in text_table(head, rows):
        say("  " + line)
    lines = ["Neighbouring frames side by side. Flicker shows as something that changes from one tile "
             "to the next and back: a shadow, a texture, an edge, a light.", ""] + md_table(head, rows)
    return {"name": "2 strip", "status": LOOK, "summary": summary, "lines": lines, "images": images}


# ------------------------------------------------------------ check 3: cuts

def classify(diffs, n):
    """The rule, in one place. Returns (class, peak, before, after)."""
    np = need_numpy()
    peak = diffs[n]
    before = float(np.median(diffs[max(1, n - WINDOW):n])) if n > 1 else 0.0
    after = float(np.median(diffs[n + 1:n + 1 + WINDOW])) if n + 1 < len(diffs) else 0.0
    if before >= LOW * peak:
        return "busy", peak, before, after          # already moving before the jump
    if after < LOW * peak:
        return "cut", peak, before, after           # one isolated spike
    return "harsh move", peak, before, after        # quiet, jump, then it stays high


def classify_hits(info, threshold):
    times, scores = scene_scores(info)
    diffs = frame_diffs(info)
    if len(diffs) != len(times):
        note("  warning: frame counts differ (%d vs %d), times may be off by a frame" % (len(diffs), len(times)))
    last = min(len(diffs), len(times))
    rows = []
    for n in (i for i, s in enumerate(scores[:last]) if s > threshold):
        cls, peak, before, after = classify(diffs, n)
        odd = cls == "cut" and n + 1 < last and diffs[n + 1] >= 0.6 * peak   # the next frame jumps back
        rows.append({"frame": n, "time": times[n], "scene": scores[n], "class": cls, "peak": peak,
                     "before": before, "after": after,
                     "note": "next frame jumps again: a single odd frame?" if odd else ""})
    for prev, cur in zip(rows, rows[1:]):
        if cur["frame"] - prev["frame"] <= GROUP_GAP:
            cur["note"] = prev["note"] = "2 jumps within %d frames: flash frame or fly-through?" % (
                cur["frame"] - prev["frame"] + 1)
    return rows, diffs, times


def plot_cuts(path, rows, diffs, times):
    """PNG with the whole curve and a close-up per hit. Returns False without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    colour = {"cut": "#257de0", "harsh move": "#f47230", "busy": "#00b894"}
    marker = {"cut": "v", "harsh move": "s", "busy": "o"}
    ink, quiet, cols = "#191919", "#666666", 6
    shown = rows[:30]
    grid = int(math.ceil(len(shown) / float(cols)))
    fig = plt.figure(figsize=(14, 3.4 + 1.9 * grid), facecolor="white")
    gs = fig.add_gridspec(grid + 1, cols, height_ratios=[1.7] + [1] * grid)
    ax = fig.add_subplot(gs[0, :])
    n = min(len(diffs), len(times))
    ax.plot(times[:n], diffs[:n], color="#8a8a8a", linewidth=1.0, zorder=1)
    for cls in colour:
        pts = [r for r in rows if r["class"] == cls]
        if pts:
            ax.scatter([r["time"] for r in pts], [r["peak"] for r in pts], s=64, marker=marker[cls],
                       color=colour[cls], edgecolors="white", linewidths=1.5, zorder=3,
                       label="%s (%d)" % (cls, len(pts)))
    ax.set_title("Frame-to-frame difference over the whole film", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("time (s)", color=quiet)
    ax.set_ylabel("difference (% of full scale)", color=quiet)
    if rows:
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, labelcolor=ink)
    offsets = list(range(CURVE[0], CURVE[1] + 1))
    top = max([r["peak"] for r in shown] or [1.0]) * 1.08
    for i, r in enumerate(shown):
        sub = fig.add_subplot(gs[1 + i // cols, i % cols])
        vals = [diffs[r["frame"] + o] if 0 <= r["frame"] + o < len(diffs) else 0.0 for o in offsets]
        sub.bar(offsets, vals, width=0.7, color=["#b5b5b5" if o else colour[r["class"]] for o in offsets])
        sub.set_ylim(0, top)
        sub.set_title("%s  %s" % (fmt_t(r["time"]), r["class"]), fontsize=8.5, color=ink, loc="left")
        sub.set_xticks([CURVE[0], 0, CURVE[1]])
        if i % cols:
            sub.set_yticklabels([])
    for a in fig.axes:
        a.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=quiet, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
        a.spines["bottom"].set_color("#c8c8c8")
    if shown:
        text = "Close-ups: frames %d to +%d around each hit, coloured bar = the hit frame." % CURVE
        if len(rows) > len(shown):
            text += " First %d of %d hits; all numbers are in cuts_curves.csv." % (len(shown), len(rows))
        fig.text(0.01, 0.006, text, color=quiet, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(str(path), dpi=110, facecolor="white")
    plt.close(fig)
    return True


def check_cuts(info, out, threshold=0.25, classified=None):
    need_video(info)
    rows, diffs, times = classified or classify_hits(info, threshold)
    out.mkdir(parents=True, exist_ok=True)
    offsets = list(range(CURVE[0], CURVE[1] + 1))
    with open(str(out / "cuts_curves.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "frame", "class", "scene_score", "peak", "before", "after"] +
                   ["d%+d" % o for o in offsets])
        for r in rows:
            w.writerow(["%.3f" % r["time"], r["frame"], r["class"], "%.3f" % r["scene"], "%.2f" % r["peak"],
                        "%.2f" % r["before"], "%.2f" % r["after"]] +
                       ["%.2f" % diffs[r["frame"] + o] if 0 <= r["frame"] + o < len(diffs) else "" for o in offsets])
    plotted = plot_cuts(out / "cuts_curves.png", rows, diffs, times)
    counts = {c: sum(1 for r in rows if r["class"] == c) for c in ("cut", "harsh move", "busy")}
    summary = "%s above %.2f: %d cut, %d harsh move, %d busy" % (
        count_of(len(rows), "hit"), threshold, counts["cut"], counts["harsh move"], counts["busy"])
    head = ["time", "frame", "scene", "peak %", "before %", "after %", "class", "note"]
    table = [[fmt_t(r["time"]), r["frame"], "%.3f" % r["scene"], "%.1f" % r["peak"], "%.1f" % r["before"],
              "%.1f" % r["after"], r["class"], r["note"] or "-"] for r in rows]
    say("cuts: " + summary)
    for line in text_table(head, table) if table else []:
        say("  " + line)
    lines = ["peak = difference to the previous frame at the hit; before / after = median of the %d frames "
             "on each side (all in %% of full scale). Rule: before >= %d %% of peak -> busy; else after "
             "< %d %% of peak -> cut; else harsh move. A heuristic, not a verdict."
             % (WINDOW, round(LOW * 100), round(LOW * 100)), ""]
    lines += md_table(head, table) if table else ["No hits."]
    lines += ["", "Numbers around every hit: `cuts_curves.csv`"]
    images = []
    if plotted:
        images.append("cuts_curves.png")
    else:
        msg = "matplotlib is not installed, so there is no plot; the curves are in cuts_curves.csv."
        say("  " + msg)
        lines.append(msg)
    status = LOOK if counts["harsh move"] or counts["busy"] or any(r["note"] for r in rows) else PASS
    return {"name": "3 cuts", "status": status, "summary": summary, "lines": lines, "images": images}


# ---------------------------------------------------------- check 4: listen

def words(text):
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return [w.replace("'", "") for w in re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)]


def check_listen(info, out, script=None, pass_mark=97.0, model="small", language=None,
                 device="cpu", download=False):
    result = {"name": "4 listen", "status": SKIP, "lines": [], "images": []}

    def skipped(reason):
        say("listen: skipped - " + reason)
        result.update(summary="skipped: " + reason, lines=[reason])
        return result

    if not info["has_audio"]:
        return skipped("the file has no audio stream")
    script_words = None
    if script:
        path = Path(script)
        if not path.is_file():
            raise CheckError("script not found: %s" % path)
        script_words = words(path.read_text(encoding="utf-8", errors="replace"))
        if not script_words:
            raise CheckError("the script %s contains no words" % path)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return skipped("faster-whisper is not installed. Install it with:  python -m pip install faster-whisper")
    np = need_numpy()
    try:
        engine = WhisperModel(model, device=device, compute_type="int8" if device == "cpu" else "default",
                              local_files_only=not download)
    except Exception as exc:
        if download:
            raise CheckError("could not load the whisper model '%s': %s" % (model, exc))
        return skipped("the whisper model '%s' is not on this computer. Run once with --download-model "
                       "(faster-whisper then fetches it from Hugging Face), or pass --model with a local folder."
                       % model)
    rc, raw, err = run(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "error", "-i", str(info["path"]),
                        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
    if rc != 0 or not raw:
        raise CheckError("ffmpeg could not read the audio:\n" + err.strip()[-400:])
    note("  transcribing %.0f s of audio with whisper '%s' on %s ..." % (len(raw) / 64000.0, model, device))
    segments, meta = engine.transcribe(np.frombuffer(raw, dtype=np.float32), language=language, beam_size=5)
    heard_text = " ".join(seg.text.strip() for seg in segments)
    out.mkdir(parents=True, exist_ok=True)
    (out / "listen_transcript.txt").write_text(heard_text + "\n", encoding="utf-8")
    heard = words(heard_text)
    lines = ["Heard (language: %s): `listen_transcript.txt`" % getattr(meta, "language", "?"), ""]
    if script_words is None:
        summary = "transcribed %d words, no --script to compare with" % len(heard)
        say("listen: " + summary)
        result.update(status=LOOK, summary=summary, lines=lines)
        return result
    matcher = difflib.SequenceMatcher(None, script_words, heard, autojunk=False)
    found = sum(block.size for block in matcher.get_matching_blocks())
    share = 100.0 * found / len(script_words)
    diffs = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        where = "word %d, after '%s'" % (i1 + 1, " ".join(script_words[max(0, i1 - 3):i1]) or "(start)")
        if tag == "delete":
            diffs.append(["missing", " ".join(script_words[i1:i2]), "-", where])
        elif tag == "insert":
            diffs.append(["extra", "-", " ".join(heard[j1:j2]), where])
        else:
            diffs.append(["different", " ".join(script_words[i1:i2]), " ".join(heard[j1:j2]), where])
    ok = share >= pass_mark
    summary = "%.1f %% of the script heard in order (%d of %d words), pass mark %g %%" % (
        share, found, len(script_words), pass_mark)
    say("listen: %s -> %s" % (summary, PASS if ok else FAIL))
    head = ["kind", "script", "heard", "where"]
    for line in text_table(head, diffs) if diffs else []:
        say("  " + line)
    lines += md_table(head, diffs) if diffs else ["Every script word was heard, in order."]
    result.update(status=PASS if ok else FAIL, summary=summary, lines=lines, share=share)
    return result


# ------------------------------------------------------------ check 5: loud

def check_loud(info, out, target=-14.0, tolerance=0.5, max_peak=-1.0, black_min=None,
               freeze_noise=-55.0, freeze_min=1.0):
    graph, maps = [], []
    if info["has_video"]:
        if black_min is None:
            black_min = 0.9 / info["fps"]          # one frame is enough
        graph.append("[0:v:0]blackdetect=d=%.4f,freezedetect=n=%gdB:d=%g[v]" % (black_min, freeze_noise, freeze_min))
        maps += ["-map", "[v]"]
    if info["has_audio"]:
        graph.append("[0:a:0]ebur128=peak=true[a]")
        maps += ["-map", "[a]"]
    if not graph:
        raise CheckError("%s has neither video nor audio" % info["path"])
    note("  measuring loudness, true peak, black and frozen frames ...")
    rc, _, err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(info["path"]),
                      "-filter_complex", ";".join(graph), *maps, "-f", "null", "-"])
    if rc != 0:
        raise CheckError("ffmpeg failed while measuring:\n" + err.strip()[-600:])
    rows, problems, look = [], [], []

    def number(pattern, text):
        m = re.search(pattern, text)
        try:
            return float(m.group(1)) if m else None
        except ValueError:
            return None
    if info["has_audio"]:
        tail = err[err.rfind("Summary:"):] if "Summary:" in err else ""
        lufs = number(r"I:\s*(-?[\d.]+)\s*LUFS", tail)
        peak = number(r"Peak:\s*(-?[\d.]+)\s*dBFS", tail)
        lra = number(r"LRA:\s*(-?[\d.]+)\s*LU", tail)
        if lufs is None or peak is None:
            problems.append("no loudness reading (silent or unreadable audio)")
            rows.append(["integrated loudness", "no reading", "%g LUFS +/- %g" % (target, tolerance), FAIL])
        else:
            ok = abs(lufs - target) <= tolerance + 1e-9
            rows.append(["integrated loudness", "%.1f LUFS" % lufs, "%g LUFS +/- %g" % (target, tolerance),
                         PASS if ok else FAIL])
            if not ok:
                problems.append("loudness %.1f LUFS is outside %g +/- %g" % (lufs, target, tolerance))
            ok = peak <= max_peak + 1e-9
            rows.append(["true peak", "%.1f dBTP" % peak, "<= %g dBTP" % max_peak, PASS if ok else FAIL])
            if not ok:
                problems.append("true peak %.1f dBTP is above %g" % (peak, max_peak))
            if lra is not None:
                rows.append(["loudness range", "%.1f LU" % lra, "(information)", "-"])
    else:
        rows.append(["integrated loudness", "no audio stream", "-", LOOK])
        look.append("no audio stream")
    details = []
    if info["has_video"]:
        black = [(float(a), float(b)) for a, b in
                 re.findall(r"black_start:([\d.]+)\s+black_end:([\d.]+)", err)]
        starts = [float(v) for v in re.findall(r"freeze_start: ([\d.]+)", err)]
        ends = [float(v) for v in re.findall(r"freeze_end: ([\d.]+)", err)]
        ends += [info["duration"]] * (len(starts) - len(ends))      # still frozen at the end
        freeze = list(zip(starts, ends))
        for label, spans, limit in (("black frames", black, "none"),
                                    ("frozen picture", freeze, "none of %g s or longer" % freeze_min)):
            total = sum(b - a for a, b in spans)
            if spans:
                longest = max(spans, key=lambda s: s[1] - s[0])
                rows.append([label, "%s, %.2f s in total (longest %.2f s at %s)" % (
                    count_of(len(spans), "stretch"), total, longest[1] - longest[0],
                    fmt_t(longest[0])), limit, LOOK])
                look.append(label)
                details += ["", "**%s**: " % label + ", ".join(
                    "%s-%s" % (fmt_t(a), fmt_t(b)) for a, b in spans[:40]) + (" ..." if len(spans) > 40 else "")]
            else:
                rows.append([label, "none", limit, PASS])
    status = FAIL if problems else LOOK if look else PASS
    summary = "; ".join("%s: %s" % (r[0], r[1]) for r in rows if r[0] != "loudness range")
    head = ["measure", "result", "target", "status"]
    say("loud: " + status)
    for line in text_table(head, rows):
        say("  " + line)
    lines = md_table(head, rows) + details
    if problems:
        lines += ["", "Failed: " + "; ".join(problems) + "."]
    return {"name": "5 loud", "status": status, "summary": summary, "lines": lines, "images": []}


# ------------------------------------------------------------------ report

def write_report(out, info, results, filename):
    out.mkdir(parents=True, exist_ok=True)
    video = info["path"]
    lines = ["# five-checks report", "", "File: `%s`  " % video.name]
    if info["has_video"]:
        lines.append("Picture: %dx%d, %.3f fps, %d frames, %s  " % (
            info["width"], info["height"], info["fps"], info["frames"], fmt_t(info["duration"])))
    lines += ["", "PASS = measured and fine. FAIL = measured and outside the limit. "
              "LOOK = the tool cannot judge this, open the images or the list. SKIPPED = did not run.", ""]
    lines += md_table(["check", "status", "result"], [[r["name"], r["status"], r["summary"]] for r in results])
    for r in results:
        lines += ["", "## %s - %s" % (r["name"], r["status"]), ""] + r["lines"]
        for img in r["images"]:
            lines += ["", "`%s`" % img, "", "![%s](%s)" % (img, img)]
    path = out / filename
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------- CLI

def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("video", help="the finished video file")
    common.add_argument("--out", metavar="DIR", help="report folder (default: five-checks_<video name>)")
    common.add_argument("--width", type=int, default=1920, help="pixel width of a strip image (default 1920)")
    fly = argparse.ArgumentParser(add_help=False)
    fly.add_argument("--fly-threshold", type=float, default=0.1, help="scene score for check 1 (default 0.1)")
    fly.add_argument("--max-strips", type=int, default=150, help="most strips check 1 exports (default 150)")
    strip = argparse.ArgumentParser(add_help=False)
    strip.add_argument("--count", type=int, default=12, help="evenly spread strips (default 12)")
    strip.add_argument("--at", metavar="T1,T2", help="extra strips at these times, e.g. 12.5,3:07.4")
    strip.add_argument("--crop", metavar="X:Y:W:H", help="look at this part of the picture only")
    strip.add_argument("--frames", type=int, default=6, help="consecutive frames per strip (default 6)")
    cuts = argparse.ArgumentParser(add_help=False)
    cuts.add_argument("--cut-threshold", type=float, default=0.25, help="scene score for check 3 (default 0.25)")
    listen = argparse.ArgumentParser(add_help=False)
    listen.add_argument("--script", metavar="FILE", help="text file with the words that should be spoken")
    listen.add_argument("--pass-mark", type=float, default=97.0, help="percent of script words needed (default 97)")
    listen.add_argument("--model", default="small", help="whisper model name or local folder (default small)")
    listen.add_argument("--language", help="spoken language, e.g. en (default: detect)")
    listen.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    listen.add_argument("--download-model", action="store_true",
                        help="allow faster-whisper to download the model once (uses the network)")
    loud = argparse.ArgumentParser(add_help=False)
    loud.add_argument("--target", type=float, default=-14.0, help="integrated loudness in LUFS (default -14)")
    loud.add_argument("--tolerance", type=float, default=0.5, help="allowed distance from the target (default 0.5)")
    loud.add_argument("--max-peak", type=float, default=-1.0, help="highest true peak in dBTP (default -1.0)")
    loud.add_argument("--black-min", type=float, help="shortest black stretch in seconds (default: one frame)")
    loud.add_argument("--freeze-noise", type=float, default=-55.0, help="freezedetect noise in dB (default -55)")
    loud.add_argument("--freeze-min", type=float, default=1.0, help="shortest freeze in seconds (default 1.0)")

    parser = argparse.ArgumentParser(
        prog="checks.py", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Five checks for a finished video. 'python checks.py VIDEO' runs all of them.",
        epilog="Exit codes: 0 nothing failed (LOOK items may remain), 1 a measured check failed, 2 could not run.")
    parser.add_argument("--version", action="version", version="five-checks " + __version__)
    sub = parser.add_subparsers(dest="command", metavar="{all,flythrough,strip,cuts,listen,loud}")
    sub.add_parser("all", parents=[common, fly, strip, cuts, listen, loud], help="run all five, write REPORT.md")
    sub.add_parser("flythrough", parents=[common, fly], help="1: strips around every sensitive scene hit")
    sub.add_parser("strip", parents=[common, strip], help="2: strips of consecutive frames (flicker)")
    sub.add_parser("cuts", parents=[common, cuts], help="3: hard cut or camera move that starts too hard?")
    sub.add_parser("listen", parents=[common, listen], help="4: transcribe and compare with the script")
    sub.add_parser("loud", parents=[common, loud], help="5: loudness, true peak, black, frozen picture")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):            # never crash on a console that lacks a character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv.insert(0, "all")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    try:
        need_tools()
        info = probe(args.video)
        out = Path(args.out) if args.out else Path("five-checks_" + info["path"].stem)
        say("five-checks %s: %s -> %s" % (__version__, info["path"].name, out))
        cmd, results = args.command, []
        if cmd == "all":
            classified = classify_hits(info, args.cut_threshold) if info["has_video"] else None
            if info["has_video"]:
                results.append(check_flythrough(info, out, args.fly_threshold, args.max_strips, args.width,
                                                cut_rows=classified[0]))
                results.append(check_strip(info, out, args.count, args.at, args.crop, args.frames, args.width))
                results.append(check_cuts(info, out, args.cut_threshold, classified))
            if args.script:
                results.append(check_listen(info, out, args.script, args.pass_mark, args.model, args.language,
                                            args.device, args.download_model))
            else:
                say("listen: skipped - no --script given")
                results.append({"name": "4 listen", "status": SKIP, "summary": "skipped: no --script given",
                                "lines": ["Pass --script FILE to compare the spoken words with the script."],
                                "images": []})
            results.append(check_loud(info, out, args.target, args.tolerance, args.max_peak, args.black_min,
                                      args.freeze_noise, args.freeze_min))
        elif cmd == "flythrough":
            results.append(check_flythrough(info, out, args.fly_threshold, args.max_strips, args.width))
        elif cmd == "strip":
            results.append(check_strip(info, out, args.count, args.at, args.crop, args.frames, args.width))
        elif cmd == "cuts":
            results.append(check_cuts(info, out, args.cut_threshold))
        elif cmd == "listen":
            results.append(check_listen(info, out, args.script, args.pass_mark, args.model, args.language,
                                        args.device, args.download_model))
        elif cmd == "loud":
            results.append(check_loud(info, out, args.target, args.tolerance, args.max_peak, args.black_min,
                                      args.freeze_noise, args.freeze_min))
        report = write_report(out, info, results, "REPORT.md" if cmd == "all" else "REPORT_%s.md" % cmd)
        say("")
        for r in results:
            say("%-13s %-8s %s" % (r["name"], r["status"], r["summary"]))
        say("report: %s" % report)
        return 1 if any(r["status"] == FAIL for r in results) else 0
    except CheckError as exc:
        note("error: %s" % exc)
        return 2
    except KeyboardInterrupt:
        note("stopped.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
