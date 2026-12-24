"""Is the movement alive or timid? Shared by look.py (plan) and check.py (video).

The measure is how fast the quickest tenth of the picture runs across the
frame, in frame widths per second: near things rush, far things crawl. A flat
curve of it means a flight without character, however smooth it is.
"""
import cv2
import numpy as np

# tempo: (least peak, least contrast between rush and calm, most peak)
TEMPO = {"calm": (0.0, 1.0, 1.2), "lively": (1.4, 3.0, 7.0), "wild": (2.4, 4.0, 11.0)}


def judge(times, fast, middle, events, tempo="lively"):
    """[(name, is good, text)] for one flight. Speeds are in widths per second."""
    if tempo not in TEMPO:
        raise SystemExit(f"plan: 'tempo' has to be one of {', '.join(TEMPO)}")
    least, contrast, most = TEMPO[tempo]
    step = times[1] - times[0]
    pulse = smooth(fast, 0.12 / step)
    quiet, peak = np.percentile(pulse, 10), np.percentile(pulse, 95)
    ratio = peak / max(quiet, 0.05)
    result = [
        ("peak speed", least <= peak <= most,
         f"{peak:.2f} widths/s (at {times[int(pulse.argmax())]:.1f} s), {tempo} needs {least:g} to {most:g}" + (
             ": fly closer to things or raise their pace" if peak < least else ": too fast to see anything" if peak > most else "")),
        ("contrast", ratio >= contrast,
         f"the rush is {ratio:.1f} times faster than the calm, {tempo} needs {contrast:g}" + (
             ": slow the calm places down, speed the passes up" if ratio < contrast else "")),
    ]
    start, length = longest_even(times, pulse, [t for t, _ in events])
    limit = 3.5 if tempo == "calm" else 2.0
    result.append(("nothing happens", length <= limit,
                   f"longest even stretch {length:.1f} s from {start:.1f} s (at most {limit:g} s)" + (
                       ": put a pass, a turn or an action there" if length > limit else "")))
    if tempo == "calm":
        depth = np.median(fast / np.maximum(middle, 1e-3))
        result.append(("depth", depth >= 1.5, f"near things move {depth:.1f} times faster than the rest (calm needs 1.5)"))
    return result


def measure(frames, fps):
    """Follow corners from frame to frame of a small copy (RGB or BGR).

    Returns times and, for each, the speed of the fastest tenth of the picture
    and of its middle, in frame widths per second.
    """
    fast, middle, before = [], [], None
    for frame in frames:
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if before is not None:
            speed = np.zeros(1)
            points = cv2.goodFeaturesToTrack(before, 200, 0.02, 6)
            if points is not None and len(points) > 7:
                moved, found, _ = cv2.calcOpticalFlowPyrLK(before, grey, points, None, winSize=(21, 21), maxLevel=3)
                kept = found.ravel() == 1
                if kept.sum() > 7:
                    speed = np.linalg.norm((moved - points)[kept, 0], axis=1) / grey.shape[1] * fps
            fast.append(np.percentile(speed, 90))
            middle.append(np.median(speed))
        before = grey
    times = (np.arange(len(fast)) + 0.5) / fps
    return times, np.array(fast), np.array(middle)


def longest_even(times, pulse, events):
    """The longest stretch with the same speed (within 20 %) and no event."""
    best, begin = (0.0, 0.0), 0
    for i in range(len(times)):
        while pulse[begin:i + 1].max() > 1.45 * max(pulse[begin:i + 1].min(), 0.03) or \
                any(times[begin] < t <= times[i] for t in events):
            begin += 1
            if begin >= i:
                break
        if times[i] - times[begin] > best[1]:
            best = (float(times[begin]), float(times[i] - times[begin]))
    return best


def smooth(values, sigma):
    size = int(3 * max(sigma, 0.5)) + 1
    kernel = np.exp(-0.5 * (np.arange(-size, size + 1) / max(sigma, 0.5)) ** 2)
    padded = np.pad(np.asarray(values, np.float64), size, mode="edge")
    return np.convolve(padded, kernel / kernel.sum(), "valid")


def strip(times, fast, middle, events, width, height=230, seconds=None):
    """The rhythm as a picture: speed over time, with the events marked."""
    seconds = seconds or times[-1]
    sheet = np.full((height, width, 3), 255, np.uint8)
    top = max(1.5, float(np.percentile(fast, 99)) * 1.15)
    x = np.asarray(times) / seconds * (width - 1)

    def row(value):
        return height - 24 - np.clip(value / top, 0, 1) * (height - 64)

    for value in np.arange(0, top, 0.5 if top < 4 else 1 if top < 9 else 2):
        y = int(row(value))
        cv2.line(sheet, (0, y), (width, y), (228, 228, 228), 1)
        label(sheet, f"{value:g}", (4, y - 3), 0.4, (150, 150, 150))
    area = np.vstack([np.column_stack([x, row(fast)]), [(x[-1], row(0)), (x[0], row(0))]])
    cv2.fillPoly(sheet, [np.int32(area)], (255, 214, 190))
    for values, colour in ((middle, (130, 130, 130)), (fast, (222, 84, 30))):
        cv2.polylines(sheet, [np.int32(np.column_stack([x, row(values)]))], False, colour, 2, cv2.LINE_AA)
    for second in range(int(seconds) + 1):
        label(sheet, f"{second}s", (int(second / seconds * (width - 1)) + 2, height - 6), 0.42, (90, 90, 90))
    for i, (t, name) in enumerate(sorted((t % seconds, name) for t, name in events)):
        at = int(t / seconds * (width - 1))
        cv2.line(sheet, (at, 0), (at, height - 22), (60, 60, 200), 1)
        label(sheet, name, (min(at + 4, width - 9 * len(name)), 13 + 13 * (i % 3)), 0.42, (60, 60, 200))
    return sheet


def label(sheet, text, at, size=0.5, colour=(0, 0, 0)):
    cv2.putText(sheet, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(sheet, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)
