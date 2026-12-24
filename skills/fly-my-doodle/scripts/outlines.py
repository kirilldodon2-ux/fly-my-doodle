"""Masks -> clean outlines.

A mask is a black and white picture of one shape, `zoom` times larger than the
drawing. An outline is a list of points in drawing pixels. Straight sides stay
straight, corners stay sharp, round parts stay round at any distance.
"""
import cv2
import numpy as np


def filled(mask):
    """The mask with all its holes closed."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, -1)
    return out > 0


def pieces(mask, smallest=0):
    """Connected parts of a mask, largest first; `smallest` is in mask pixels."""
    count, zones, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    order = sorted(range(1, count), key=lambda i: -stats[i, 4])
    return [zones == i for i in order if stats[i, 4] >= smallest]


def outlines(mask, zoom, unit=1.0, holes=False, smooth=1.6, by_hand=False):
    """All outer borders of a mask, and with `holes` its inner borders too.

    Returns (points, is_hole) pairs. `unit` is the size of the unevenness to
    ignore, in drawing pixels: 1 for clean flat art, more for rough pencil.
    `by_hand`: follow the line as it was drawn instead of making it straight.
    """
    mode = cv2.RETR_CCOMP if holes else cv2.RETR_EXTERNAL
    contours, tree = cv2.findContours(mask.astype(np.uint8), mode, cv2.CHAIN_APPROX_NONE)
    result = []
    for i in np.argsort([-cv2.contourArea(c) for c in contours]):
        area = cv2.contourArea(contours[i]) / zoom ** 2
        if area < 5 * unit ** 2 or len(contours[i]) < 8:
            continue
        points = contours[i][:, 0].astype(np.float64)
        points = follow(points, zoom, unit) if by_hand else clean(points, area, zoom, unit, smooth)
        if len(points) >= 3:
            result.append((points, bool(tree[0][i][3] >= 0)))
    return result


def outline(mask, zoom, unit=1.0, smooth=1.6, by_hand=False):
    """The outer border of the largest part of a mask."""
    found = outlines(mask, zoom, unit, False, smooth, by_hand)
    return found[0][0] if found else np.zeros((0, 2))


def clean(points, area, zoom, unit, smooth):
    """Rebuild one traced border from straight sides and smooth curves."""
    count = len(points)
    circle = round_shape(points, unit * zoom)
    if circle is not None:
        return (circle + 0.5) / zoom
    detail = np.clip(np.sqrt(area) * 0.06, 1.5 * unit, 2.6 * unit)
    corners = cv2.approxPolyDP(points.astype(np.int32)[:, None], float(detail * zoom), True)[:, 0]
    if len(corners) < 3:
        return (points + 0.5)[:: max(1, count // 8)] / zoom
    index = sorted({int(np.abs(points - c).sum(axis=1).argmin()) for c in corners})
    runs = [points[np.arange(a, b + 1) % count] for a, b in zip(index, index[1:] + [index[0] + count])]
    turns = [slow_turn(points, start, len(runs[k - 1]), len(runs[k]), unit * zoom) for k, start in enumerate(index)]
    # Hand-drawn straight lines wobble a little. A curve keeps turning the same
    # way over several vertices, and its sides bulge.
    n = len(index)
    joined = steady_turns(turns)
    curved = [(joined[k] or joined[(k + 1) % n]) and bulge(run) > 0.4 * unit * zoom for k, run in enumerate(runs)]
    joined = [j and curved[k - 1] and curved[k] for k, j in enumerate(joined)]
    sides = list(zip(runs, curved))
    if not any(joined):
        return sharpen((polygon_corners(sides, zoom, unit) + 0.5) / zoom, unit)
    if all(joined):
        return (soften(points, smooth * unit * zoom, closed=True) + 0.5) / zoom
    first = joined.index(False)
    order = [(first + i) % len(index) for i in range(len(index))]
    vertices = polygon_corners(sides, zoom, unit)
    result, run = [], []
    for position, k in enumerate(order):
        if not joined[k]:
            if run:
                result.extend(soften(np.vstack(run), smooth * unit * zoom, ends=(None, vertices[k]))[:-1])
                run = []
            result.append(vertices[k])
        if sides[k][1]:
            run.append(sides[k][0] if not run else sides[k][0][1:])
    if run:
        result.extend(soften(np.vstack(run), smooth * unit * zoom, ends=(None, vertices[first]))[:-1])
    return (drop_doubles(np.array(result), 0.3 * zoom) + 0.5) / zoom


def follow(points, zoom, unit):
    """One border as a hand drew it: sharp corners stay, the rest flows."""
    size = unit * zoom
    circle = round_shape(points, 0.5 * size)
    if circle is not None:
        return (circle + 0.5) / zoom
    n, wide = len(points), int(round(4 * size))
    if n < 5 * wide:
        return (soften(points, 0.8 * size, closed=True) + 0.5) / zoom

    def turn(reach):  # of the border around every point, in degrees
        to, off = points - np.roll(points, reach, axis=0), np.roll(points, -reach, axis=0) - points
        return np.abs(np.degrees(np.arctan2(to[:, 0] * off[:, 1] - to[:, 1] * off[:, 0], (to * off).sum(axis=1))))

    whole, close = turn(wide), turn(max(2, wide // 2))
    corners = []
    for i in np.argsort(-whole - close):  # a corner turns in one spot, a bend all along
        if whole[i] < 42 or close[i] < 0.8 * whole[i]:
            continue
        if all(min(abs(i - k), n - abs(i - k)) > wide for k in corners):
            corners.append(int(i))
    if not corners:
        return (soften(points, 1.4 * size, closed=True) + 0.5) / zoom
    corners.sort()
    result = []
    for a, b in zip(corners, corners[1:] + [corners[0] + n]):
        run = points[np.arange(a, b + 1) % n]
        chord = run[-1] - run[0]
        length = np.linalg.norm(chord)
        straight = length > size and np.abs((run - run[0]) @ np.array([-chord[1], chord[0]])).max() < 0.8 * size * length
        result.extend(run[:1] if straight else soften(run, 1.4 * size)[:-1])
    return (np.array(result) + 0.5) / zoom


def round_shape(points, unit):
    """The exact circle or ellipse a border follows, or None if it does not."""
    if len(points) < 40:
        return None
    (x, y), (w, h), tilt = cv2.fitEllipse(np.float32(points))
    if min(w, h) < 6 * unit or not np.isfinite([x, y, w, h]).all():
        return None
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    local = (points - [x, y]) @ np.array([[c, -s], [s, c]]) / [w / 2, h / 2]
    miss = np.abs(np.linalg.norm(local, axis=1) - 1) * min(w, h) / 2
    if np.percentile(miss, 96) > max(0.9 * unit, 0.012 * min(w, h)) or miss.max() > 3 * unit:
        return None
    a = np.linspace(0, 2 * np.pi, int(np.clip(1.5 * max(w, h) / unit, 32, 120)), endpoint=False)
    ring = np.stack([np.cos(a) * w / 2, np.sin(a) * h / 2], axis=1)
    return ring @ np.array([[c, s], [-s, c]]) + [x, y]


def slow_turn(points, at, before, after, unit):
    """The turn at a vertex in degrees if it is part of a curve, otherwise 0.

    A corner turns in one spot, a curve keeps turning all along its sides.
    """
    near, far = 3.0 * unit, 0.5 * min(before, after)
    if far < 1.7 * near:
        return 0.0

    def turn(reach):
        reach = int(reach)
        a, b, c = points[(at - reach) % len(points)], points[at], points[(at + reach) % len(points)]
        side = np.sign((b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0])
        return angle_between(b - a, c - b) * side

    whole = turn(far)
    return whole if 6 < abs(whole) < 75 and abs(turn(near)) < 0.72 * abs(whole) else 0.0


def steady_turns(turns, least=28):
    """Mark runs of neighbours that turn one way by at least so many degrees."""
    n = len(turns)
    marks = [False] * n
    for k in range(n):
        if turns[k] == 0 or (turns[k - 1] * turns[k] > 0 and not all(t * turns[k] > 0 for t in turns)):
            continue  # not the first vertex of a run
        run = [k]
        while len(run) < n and turns[(run[-1] + 1) % n] * turns[k] > 0:
            run.append((run[-1] + 1) % n)
        if len(run) > 1 and abs(sum(turns[i] for i in run)) >= least:
            for i in run:
                marks[i] = True
    return marks


def bulge(run):
    """How far a piece of border bends away from the straight line."""
    chord = run[-1] - run[0]
    length = max(np.linalg.norm(chord), 1e-6)
    away = (run - run[0]) @ np.array([-chord[1], chord[0]]) / length
    third = max(len(run) // 3, 1)
    ends = np.r_[away[:third], away[-third:]].mean()
    return abs(away[third:-third].mean() - ends) if len(run) > 3 * third - 1 and len(run) > 6 else 0.0


def polygon_corners(sides, zoom, unit):
    """Vertices of the straight-sided version: neighbours meet at a point."""
    lines = []
    for run, curved in sides:
        trim = int(len(run) * 0.12)
        long_enough = len(run) > 6 * unit * zoom
        lines.append(fit_line(run[trim:len(run) - trim]) if long_enough and not curved else None)
    result = []
    for k, (run, _) in enumerate(sides):
        corner, before, after = run[0], lines[k - 1], lines[k]
        if before is not None and after is not None:
            meeting = intersect(before, after)
            if meeting is not None and np.linalg.norm(meeting - corner) < 3.0 * unit * zoom:
                corner = meeting
        result.append(corner)
    return np.array(result)


def soften(points, sigma, closed=False, ends=None):
    """Smooth a dense line and keep only the points it needs."""
    reach = int(3 * sigma) + 1
    x = np.arange(-reach, reach + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    if closed:
        around = np.take(points, np.arange(-reach, len(points) + reach), axis=0, mode="wrap")
    else:
        points = points.copy()
        if ends and ends[1] is not None:
            points[-1] = ends[1]
        steps = np.arange(1, reach + 1)
        head = 2 * points[0] - points[np.minimum(steps, len(points) - 1)][::-1]
        tail = 2 * points[-1] - points[np.maximum(len(points) - 1 - steps, 0)]
        around = np.vstack([head, points, tail])
    smooth = np.stack([np.convolve(around[:, k], kernel, "valid") for k in (0, 1)], axis=1)
    fine = np.round(smooth * 64).astype(np.int32)[:, None]
    kept = cv2.approxPolyDP(fine, 0.22 * 64, closed)[:, 0]
    return kept / 64.0


def sharpen(polygon, unit=1.0, tiny=5.0, short=12.0, reach=14.0):
    """Turn blunt tips back into points.

    A thin tip loses its last pixels to blur and ends in a small flat side.
    Such a side is replaced by the place where its two neighbours meet.
    """
    points = [p for p in polygon]
    checked = 0
    while len(points) > 3 and checked < len(points):
        n = len(points)
        sides = np.array([np.linalg.norm(points[i] - points[i - 1]) for i in range(n)])
        i = int(np.argsort(sides)[checked])
        if sides[i] > short * unit:
            break
        a, b = points[i - 1], points[i]
        enter, leave = a - points[i - 2], points[(i + 1) % n] - b
        middle, tip = (a + b) / 2, intersect((a, enter), (b, leave))
        far = np.inf if tip is None else np.linalg.norm(tip - middle)
        pointed = enter @ leave < 0
        limit = min(reach * unit, 0.25 * sides.max() + 2) if pointed else 3.0 * unit
        if far < limit:
            points[i] = tip
        elif sides[i] < tiny * unit:
            points[i] = middle
        else:
            checked += 1
            continue
        del points[i - 1]
        checked = 0
    return np.array(points)


def drop_doubles(points, gap):
    keep = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > gap
    return points[keep] if keep.sum() >= 3 else points


def fit_line(points):
    """Best straight line through points: (centre, direction)."""
    centre = points.mean(axis=0)
    direction = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    return centre, direction


def intersect(first, second):
    """Meeting point of two (point, direction) lines, None if parallel."""
    (p, d), (q, e) = first, second
    cross = d[0] * e[1] - d[1] * e[0]
    if abs(cross) < 1e-3 * max(np.linalg.norm(d) * np.linalg.norm(e), 1e-9):
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / cross
    return p + t * d


def angle_between(a, b):
    cosine = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


# ------------------------------------------------ parts hidden by other shapes

def finish_hidden(polygon, hidden, unit=1.0):
    """Complete a shape that is partly covered by a nearer one.

    `hidden` marks the points of the outline that lie on the cover. A round
    shape becomes a whole ellipse again. Otherwise the two visible sides that
    run under the cover go on until they meet, as a person would finish them.
    """
    if not hidden.any() or hidden.all():
        return polygon
    whole = whole_ellipse(polygon, hidden, unit)
    if whole is not None:
        return whole
    first = next(i for i in range(len(polygon)) if hidden[i] and not hidden[i - 1])
    ring, flags = np.roll(polygon, -first, axis=0), np.roll(hidden, -first)
    run = int(np.argmin(flags))
    if flags[run:].any() or len(ring) - run < 2 or run < 2:
        return polygon
    before, after, enter, leave = ring[-1], ring[run], ring[0], ring[run - 1]
    meeting = intersect((enter, enter - before), (leave, leave - after))
    if meeting is not None:
        ahead = (meeting - enter) @ (enter - before) > 0 and (meeting - leave) @ (leave - after) > 0
        reach = max(np.ptp(polygon[:, 0]), np.ptp(polygon[:, 1]))
        if ahead and np.linalg.norm(meeting - (enter + leave) / 2) < reach:
            return np.vstack([ring[run:], enter[None], meeting[None], leave[None]])
    return polygon


def whole_ellipse(polygon, hidden, unit):
    """The full ellipse whose visible part this outline is, or None."""
    dense, seen = [], []
    for i in range(len(polygon)):
        a, b = polygon[i - 1], polygon[i]
        steps = max(2, int(np.linalg.norm(b - a) / (2 * unit)))
        t = np.linspace(0, 1, steps, endpoint=False)[:, None]
        dense.append(a + (b - a) * t)
        seen.append(np.full(steps, not (hidden[i - 1] or hidden[i])))
    dense, seen = np.vstack(dense), np.concatenate(seen)
    visible = dense[seen]
    if len(visible) < 16:
        return None
    (x, y), (w, h), tilt = cv2.fitEllipse(np.float32(visible))
    if min(w, h) < 8 * unit or max(w, h) > 2.2 * max(np.ptp(polygon, axis=0)):
        return None
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    local = (visible - [x, y]) @ np.array([[c, -s], [s, c]]) / [w / 2, h / 2]
    miss = np.abs(np.linalg.norm(local, axis=1) - 1) * min(w, h) / 2
    angles = np.degrees(np.arctan2(local[:, 1], local[:, 0]))
    covered = len(np.unique((angles // 10).astype(int))) * 10
    if np.percentile(miss, 95) > 1.4 * unit or covered < 130:
        return None
    a = np.linspace(0, 2 * np.pi, int(np.clip(max(w, h) / unit, 32, 120)), endpoint=False)
    ring = np.stack([np.cos(a) * w / 2, np.sin(a) * h / 2], axis=1)
    return ring @ np.array([[c, s], [-s, c]]) + [x, y]


def go_on_behind(chain, hidden, floor, out_of_sight):
    """Redraw the parts of a horizon line that a nearer thing covers.

    Both visible ends go on under the cover until they meet; if they would
    not, a straight line joins them. An end that has no other side runs down
    to the ground. `out_of_sight(a, b)` tells if a line stays covered.
    """
    def foot(p, u):
        """Where an end reaches the ground: steeper until it is hidden."""
        run = 0.25 if u[1] < 0.05 else np.clip(abs(u[0] / u[1]), 0.25, 3.0)
        for part in (1.0, 0.6, 0.3, 0.1, 0.0):
            spot = p + np.array([np.sign(u[0]) * run * part, 1.0]) * (floor - p[1])
            if out_of_sight(p, spot):
                break
        return spot

    result, i, n = [], 0, len(chain)
    while i < n:
        if not hidden[i]:
            result.append(chain[i])
            i += 1
            continue
        end = i
        while end < n and hidden[end]:
            end += 1
        left = heading(chain[:i][::-1]) if i > 0 else None
        right = heading(chain[end:]) if end < n else None
        if left is not None and right is not None:
            (a, u), (b, v) = left, right
            meeting = intersect((a, u), (b, v))
            good = meeting is not None and (meeting - a) @ u > 0 and (meeting - b) @ v > 0
            good = good and min(a[0], b[0]) < meeting[0] < max(a[0], b[0])
            good = good and min(a[1], b[1]) - 0.35 * abs(b[0] - a[0]) < meeting[1] < floor
            if good and out_of_sight(a, meeting) and out_of_sight(meeting, b):
                result.append(meeting)
            elif not out_of_sight(a, b):  # two separate hills
                result += [foot(a, u), foot(b, v)]
        elif left or right:
            result.append(foot(*(left or right)))
        i = end
    return np.array(result)


def heading(points, reach=30.0):
    """(first point, direction in which the line arrives at it)."""
    first = points[0]
    back = next((p for p in points[1:] if np.linalg.norm(p - first) > reach), points[-1])
    way = first - back
    return first, way / max(np.linalg.norm(way), 1e-9)


# --------------------------------------------------------------- mountain lines

def split_peaks(chain, base_y, prominence=6.0):
    """Cut a mountain line into separate peaks at its valleys."""
    heights = chain[:, 1]
    valleys, low, high = [], 0, 0
    looking_for_peak = True
    for i in range(len(chain)):
        if looking_for_peak:
            if heights[i] > heights[low]:
                low = i
            if heights[low] - heights[i] > prominence:
                valleys.append(low)
                looking_for_peak, high = False, i
        else:
            if heights[i] < heights[high]:
                high = i
            if heights[i] - heights[high] > prominence:
                looking_for_peak, low = True, i
    cuts = [0] + [v for v in valleys if 0 < v < len(chain) - 1] + [len(chain) - 1]
    return [Peak(chain[a:b + 1], base_y) for a, b in zip(cuts, cuts[1:]) if b > a]


class Peak:
    """One peak of a mountain line. Its slopes go on down to the base line."""

    def __init__(self, part, base_y):
        self.part, self.base_y = part, base_y
        top = int(part[:, 1].argmin())
        self.height = part[top, 1]
        self.leans = [slope(part[:top + 1][::-1]), slope(part[top:])]

    def polygon(self):
        (x0, y0), (x1, y1) = self.part[0], self.part[-1]
        left = [x0 - self.leans[0] * (self.base_y - y0), self.base_y]
        right = [x1 + self.leans[1] * (self.base_y - y1), self.base_y]
        return np.vstack([left, self.part, right])

    def covers(self, spots):
        """How much of the given spots (lists of points) lies behind this peak."""
        shape = np.float32(self.polygon())
        return sum(cv2.pointPolygonTest(shape, p, False) > 0 for spot in spots for p in spot)

    def make_way(self, spots):
        """Steepen the hidden slopes until they hide no detail of a neighbour."""
        for side in (0, 1):
            while self.leans[side] > -0.2 and spots:
                before = self.covers(spots)
                kept, self.leans[side] = self.leans[side], self.leans[side] - 0.1
                if self.covers(spots) == before:
                    self.leans[side] = kept
                    break


def slope(side):
    """Sideways step per pixel down for one side of a peak, listed from the top."""
    lower = side[-1]
    upper = next((p for p in side[::-1] if np.linalg.norm(p - lower) > 12), side[0])
    run = lower - upper
    return float(np.clip(abs(run[0]) / abs(run[1]), 0, 0.7)) if abs(run[1]) > 1 else 0.0


# --------------------------------------------------------------- cutting pieces

def shatter(polygon, count, random):
    """Cut a shape into pieces: triangles if it is angular, tiles if it is round."""
    low, high = polygon.min(axis=0), polygon.max(axis=0)
    contour = np.float32(polygon)
    angular = len(polygon) <= 16
    points = [p for p in polygon] if angular else []
    spacing = np.sqrt(cv2.contourArea(contour) / max(count, 4)) * 1.05
    for _ in range(4000):
        p = random.uniform(low, high)
        inside = cv2.pointPolygonTest(contour, p.tolist(), True)
        if inside > spacing * (0.35 if angular else 0.15) and \
                (not points or min(np.linalg.norm(p - q) for q in points) > spacing * 0.8):
            points.append(p)
    points = np.array(points)
    return triangles(polygon, points) if angular else tiles(polygon, points)


def triangles(polygon, points):
    low, size, contour = polygon.min(axis=0), np.ptp(polygon, axis=0), np.float32(polygon)
    divider = cv2.Subdiv2D((int(low[0]) - 5, int(low[1]) - 5, int(size[0]) + 12, int(size[1]) + 12))
    for p in points:
        divider.insert((float(p[0]), float(p[1])))
    result = []
    for t in divider.getTriangleList().reshape(-1, 3, 2):
        index = [np.linalg.norm(points - corner, axis=1).argmin() for corner in t]
        triangle = points[index]
        if np.abs(triangle - t).max() > 0.5 or len(set(index)) < 3:
            continue
        if cv2.pointPolygonTest(contour, triangle.mean(axis=0).tolist(), False) > 0:
            result.append(triangle)
    return result


def tiles(polygon, points):
    """Every piece is the part of the shape that is closest to its own point."""
    result = []
    for i, p in enumerate(points):
        cell = polygon
        for j, q in enumerate(points):
            if i != j and len(cell):
                cell = cut(cell, (p + q) / 2, p - q)
        if len(cell) >= 3:
            result.append(cell)
    return result


def cut(polygon, point, normal):
    """The part of a polygon on the side of a line that `normal` points to."""
    side = (polygon - point) @ normal
    result = []
    for k in range(len(polygon)):
        a, b, u, v = polygon[k - 1], polygon[k], side[k - 1], side[k]
        if (u >= 0) != (v >= 0):
            result.append(a + (b - a) * u / (u - v))
        if v >= 0:
            result.append(b)
    return np.array(result).reshape(-1, 2)
