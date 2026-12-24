"""Check a finished flight: python3 check.py plan.json flight.mp4 [sheet.png]

Reads the exported file, not the render settings, and reports frozen, black
and stray frames, jerks of the camera, the loop seam, timid or hurried motion,
and how closely the first frame repeats the drawing. The sheet shows 24 frames
of the film with its rhythm below: look at it, numbers do not see everything.
Exit code 1 means something has to be fixed.
"""
import argparse
import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np

import rhythm
from camera import Camera
from drawing import load_image
from solids import View

SMALL = 270  # width of the copies used for measuring


def probe(path):
    answer = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=width,height,avg_frame_rate,nb_read_frames,pix_fmt,codec_name", "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    stream = json.loads(answer.stdout)["streams"][0]
    top, bottom = map(int, stream["avg_frame_rate"].split("/"))
    return stream["width"], stream["height"], top / bottom, int(stream["nb_read_frames"]), stream["pix_fmt"]


def read_frames(path):
    """First frame in full size and all the frames as small colour copies."""
    video, first, small = cv2.VideoCapture(str(path)), None, []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if first is None:
            first = frame
        height = round(frame.shape[0] * SMALL / frame.shape[1])
        small.append(cv2.resize(frame, (SMALL, height), interpolation=cv2.INTER_AREA))
    return first, np.array(small)


def difference(a, b):
    return float(np.abs(a.astype(np.int16) - b).mean())


def unevenness(before, now, after):
    """How abruptly the picture moves from frame to frame: 0 is even, 1 is a jerk.

    Points of the middle frame are followed one frame back and one frame on.
    The change of their speed is compared with the speed itself, so a lost
    frame shows in a slow stretch as well as in a rush. The calmest quarter of
    the points counts: one thing that jumps is an action, everything together
    is a jerk.
    """
    before, now, after = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (before, now, after))
    points = cv2.goodFeaturesToTrack(now, 160, 0.02, 6)
    if points is None or len(points) < 8:
        return np.nan
    back, seen_back, _ = cv2.calcOpticalFlowPyrLK(now, before, points, None, winSize=(21, 21), maxLevel=3)
    on, seen_on, _ = cv2.calcOpticalFlowPyrLK(now, after, points, None, winSize=(21, 21), maxLevel=3)
    keep = (seen_back.ravel() == 1) & (seen_on.ravel() == 1)
    if keep.sum() < 8:
        return np.nan
    came, went = (points - back)[keep].reshape(-1, 2), (on - points)[keep].reshape(-1, 2)
    speed = (np.linalg.norm(came, axis=1) + np.linalg.norm(went, axis=1)) / 2
    return float(np.percentile(np.linalg.norm(went - came, axis=1) / (speed + 0.4), 25))


def path_change(plan):
    """How suddenly the planned path of the camera changes, frame by frame.

    Nine spots half a frame width ahead are followed from one frame to the
    next. Returns the largest change of their speed in pixels of the small
    copies, always counted at 60 frames per second.
    """
    camera = Camera(plan, View(plan["frame"]["centre"], plan["frame"]["width"]))
    spots = 0.5 * np.array([[x, y, 1.0] for x in (-0.4, 0, 0.4) for y in (-0.4, 0, 0.4)])
    shifts = []
    for i in range(int(plan["seconds"] * 60) + 2):
        (turn, place), (next_turn, next_place) = camera.pose((i - 1) / 60), camera.pose(i / 60)
        seen = (spots @ turn + place - next_place) @ next_turn.T
        shifts.append(SMALL * (seen[:, :2] / seen[:, 2:] - spots[:, :2] / spots[:, 2:]))
    return np.linalg.norm(np.diff(shifts, axis=0), axis=2).max(axis=1)


def busy(plan, seconds):
    """Is something acting at these moments? A falling beam that fills the frame
    looks like a jerk of the camera."""
    result = np.zeros(len(seconds), bool)
    orders = [(o.get("t", 1.0), o.get("seconds", 1.0) + o.get("hang", 0)) for layer in plan["layers"] for o in layer.get("act", [])]
    orders += [(layer["break"].get("t", 1.0), layer["break"].get("seconds", 1.0)) for layer in plan["layers"] if "break" in layer]
    for start, length in orders:
        since = seconds - start + 0.45  # moves wind up before they start
        if plan.get("loop", True):
            since = since % plan["seconds"]
        result |= (since >= 0) & (since < length + 0.9)
    return result


def drawing_match(plan, folder, first):
    """Share of the first frame that has the same colour as the drawing."""
    frame = plan["frame"]
    image = load_image(folder / plan["image"])
    height, width = first.shape[:2]
    scale = width / frame["width"]
    matrix = np.float64([[scale, 0, width / 2 - frame["centre"][0] * scale],
                         [0, scale, height / 2 - frame["centre"][1] * scale]])
    target = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC, borderValue=(1, 2, 3))
    inside = cv2.warpAffine(np.full(image.shape[:2], 255, np.uint8), matrix, (width, height)) > 250
    if plan.get("style") == "paper":  # the grain of the paper is no difference
        first, target = (cv2.GaussianBlur(x, (0, 0), width / 400) for x in (first, target))
    # Edges of a small drawing are always softer than the redrawn ones.
    edges = cv2.morphologyEx(target, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2) > 24
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    look = inside & ~edges
    close = np.abs(first[..., ::-1].astype(int) - target).max(axis=2) < 40
    return float(close[look].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=pathlib.Path)
    parser.add_argument("video", type=pathlib.Path)
    parser.add_argument("sheet", type=pathlib.Path, nargs="?", help="where to put the picture with frames and rhythm")
    options = parser.parse_args()
    plan = json.loads(options.plan.read_text("utf-8"))
    width, height, fps, count, pixels = probe(options.video)
    first, frames = read_frames(options.video)
    failed = []

    def report(name, good, text):
        print(f"{'ok  ' if good else 'FIX '} {name}: {text}")
        if not good:
            failed.append(name)

    wanted = round(plan["seconds"] * fps)
    report("file", count == wanted and pixels == "yuv420p",
           f"{width}x{height}, {fps:g} fps, {count} frames of {wanted}, {count / fps:.2f} s, {pixels}")

    steps = np.array([difference(a, b) for a, b in zip(frames, frames[1:])])
    usual = float(np.median(steps))
    frozen = np.flatnonzero(steps < max(0.02, usual * 0.06)) + 1
    report("frozen frames", len(frozen) == 0, times(frozen, fps))

    blank = [i for i, f in enumerate(frames) if f.mean() < 6 or f.std() < 3]
    report("black or empty frames", not blank, times(blank, fps))

    # A stray frame differs from both neighbours while they look alike.
    stray = [i for i in range(1, len(frames) - 1)
             if min(steps[i - 1], steps[i]) > 2.2 * difference(frames[i - 1], frames[i + 1]) + 0.3]
    report("stray frames", not stray, times(stray, fps))

    around = np.array([np.median(steps[max(0, i - 6):i + 7]) for i in range(len(steps))])
    # A big thing that sweeps out of the frame builds up over a few frames, a cut
    # (or a thing that goes through the lens) comes out of nowhere.
    ramp = steps > 3.0 * np.r_[steps[0], steps[:-1]] + 1.0
    jumps = np.flatnonzero((steps > 2.6 * around + 1.0) & ramp) + 1
    report("sudden cuts", len(jumps) == 0, times(jumps, fps))

    path = path_change(plan)
    report("camera path", path.max() < 1.6, f"largest change {path.max():.2f} px of {SMALL} at {path.argmax() / 60:.2f} s (at most 1.6)")
    uneven = np.array([unevenness(*frames[i - 1:i + 2]) for i in range(1, len(frames) - 1)])
    jerks = np.where(np.isfinite(uneven), uneven, 0) > 0.5
    acting = busy(plan, np.arange(1, len(frames) - 1) / fps)
    unexplained, at_action = np.flatnonzero(jerks & ~acting) + 1, np.flatnonzero(jerks & acting) + 1
    report("jerks", len(unexplained) == 0, times(unexplained, fps) +
           (f"; during an action, look whether it is meant: {times(at_action, fps)}" if len(at_action) else ""))

    if plan.get("loop", True):
        seam = difference(frames[-1], frames[0])
        near = float(np.mean([*steps[:3], *steps[-3:]]))
        report("loop seam", seam < 1.5 * near + 0.1, f"{seam:.2f} against {near:.2f} for neighbouring frames")

    # The first frames count as well: the flight of a loop has no beginning.
    around = [*frames, frames[0]] if plan.get("loop", True) else frames
    moments, fast, middle = rhythm.measure(around, fps)
    events = plan_events(plan)
    for name, good, text in rhythm.judge(moments, fast, middle, events, plan.get("tempo", "lively")):
        report(name, good, text)

    match = drawing_match(plan, options.plan.resolve().parent, first)
    report("first frame = drawing", match > 0.97, f"{match:.1%} of the surface has the same colour")
    if options.sheet:
        cv2.imwrite(str(options.sheet), contact_sheet(frames, fps, rhythm.strip(moments, fast, middle, events, 8 * SMALL, seconds=count / fps)))
        print(f"\nsheet to look at: {options.sheet}")
    print("\nAll checks passed." if not failed else f"\nTo fix: {', '.join(failed)}")
    sys.exit(bool(failed))


def plan_events(plan):
    """[(time, name)] of everything that the plan lets happen."""
    events = []
    for layer in plan["layers"]:
        for order in layer.get("act", []):
            events.append((float(order.get("t", 1.0)) % plan["seconds"], f"{layer['name']}: {order['do']}"))
        if "break" in layer:
            events.append((float(layer["break"].get("t", 1.0)), f"{layer['name']}: {layer['break'].get('style', 'shatter')}"))
    return sorted(events)


def contact_sheet(frames, fps, strip):
    """24 frames in rows of eight, the rhythm below."""
    rows, size = [], frames[0].shape[:2]
    for row in range(3):
        cells = []
        for i in range(row * 8, row * 8 + 8):
            number = min(int(i * len(frames) / 24), len(frames) - 1)
            cell = frames[number].copy()
            cell[:, -1:] = cell[-1:] = 255
            rhythm.label(cell, f"{number / fps:.1f}", (5, 16))
            cells.append(cell)
        rows.append(np.hstack(cells))
    return np.vstack(rows + [cv2.resize(strip, (8 * size[1], strip.shape[0]))])


def times(frames, fps):
    if len(frames) == 0:
        return "none"
    shown = ", ".join(f"{i / fps:.2f} s" for i in list(frames)[:8])
    return f"{len(frames)}: {shown}{' ...' if len(frames) > 8 else ''}"


if __name__ == "__main__":
    main()
