"""Render a flight: python3 render.py plan.json flight.mp4 [--preview] [--at 1.5]

Every frame is the average of many slightly shifted moments. That gives real
motion blur and clean edges at the same time.
"""
import argparse
import json
import multiprocessing
import pathlib
import subprocess
import sys
import time

import cv2
import numpy as np

from camera import Camera
from scene import Scene
from solids import Floor, Piece, View, smoothstep

SUBPIXEL = 4  # bits after the point in polygon coordinates
NEAR = 0.01  # nothing closer than this is drawn
LIGHT = np.array([0.42, 0.75])  # where shadows fall, per unit of depth


def to_linear(colour):
    """sRGB 0-255 -> linear light 0-65535, so blur mixes like real light."""
    c = np.asarray(colour, np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) * 65535


def to_screen(linear):
    c = np.clip(linear / 65535, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055) * 255


class Painter:
    """Draws the scene into one small moment of time."""

    def __init__(self, plan, folder, scale=1.0):
        self.camera = Camera(plan, View(plan["frame"]["centre"], plan["frame"]["width"]))
        self.scene = Scene(plan, folder, self.camera)
        width, height = plan["frame"]["size"]
        self.size = (int(round(width * scale / 2)) * 2, int(round(height * scale / 2)) * 2)
        self.fps = plan["frame"].get("fps", 60)
        self.shutter = plan["frame"].get("shutter", 0.6)
        self.loop = plan.get("loop", True)
        self.rise = plan.get("relief_seconds", 1.6)
        self.length = self.scene.length
        self.sky = tuple(to_linear(self.scene.sky))
        behind = plan.get("backdrop_depth")
        for body in self.scene.bodies:  # from far to near
            prepare(body.slab)
            if not isinstance(body, Piece):
                body.gap = (behind - body.order) if behind else 0.12 * body.order
                behind = body.order if not behind or body.order < behind - 1e-6 else behind

    # -- geometry ------------------------------------------------------------

    def project(self, points):
        width, height = self.size
        z = points[:, 2]
        x = points[:, 0] / z * width + width / 2 + self.jitter[0] - 0.5
        y = points[:, 1] / z * width + height / 2 + self.jitter[1] - 0.5
        return np.stack([x, y], axis=1)

    def on_screen(self, polygons):
        """Polygons in camera space -> pixel polygons, only those in the frame."""
        ready = []
        for polygon in polygons:
            if polygon[:, 2].min() < NEAR:
                polygon = clip_near(polygon)
                if len(polygon) < 3:
                    continue
            flat = self.project(polygon)
            if np.abs(flat).max() > 30000:  # too large for the pixel grid
                polygon = clip_sides(polygon)
                if len(polygon) < 3:
                    continue
                flat = self.project(polygon)
            if (flat.max(axis=0) < 0).any() or (flat.min(axis=0) > self.size).any():
                continue
            ready.append(np.round(flat * (1 << SUBPIXEL)).astype(np.int32))
        return ready

    def fill(self, canvas, polygons, colour):
        """Fill polygons (camera space) as one shape; a second one is a hole."""
        ready = self.on_screen(polygons)
        if ready:
            cv2.fillPoly(canvas, ready, colour, cv2.LINE_8, SUBPIXEL)

    def window(self, polygons):
        """(slices of the frame, mask) of a shape, or None if it is not seen."""
        ready = self.on_screen(polygons)
        if not ready:
            return None
        points = np.concatenate(ready) / (1 << SUBPIXEL)
        low = np.clip(np.floor(points.min(axis=0)).astype(int) - 1, 0, self.size)
        high = np.clip(np.ceil(points.max(axis=0)).astype(int) + 2, 0, self.size)
        if (high <= low).any():
            return None
        mask = np.zeros((high[1] - low[1], high[0] - low[0]), np.uint8)
        cv2.fillPoly(mask, [p - np.int32(low << SUBPIXEL) for p in ready], 255, cv2.LINE_8, SUBPIXEL)
        return (slice(low[1], high[1]), slice(low[0], high[0])), mask

    def paste(self, canvas, slab, turn, shift, front):
        """Fill the face of a slab with its piece of the picture."""
        seen = self.window(split(front, slab.sizes))
        if seen is None:
            return
        (rows, columns), mask = seen
        width, height = self.size
        texture = slab.texture
        lens = np.array([[width, 0, width / 2 + self.jitter[0] - 0.5 - columns.start],
                         [0, width, height / 2 + self.jitter[1] - 0.5 - rows.start], [0, 0, 1]])
        # texture pixel -> drawing pixel -> space -> screen
        left, top = np.multiply(texture.corner, texture.zoom) + 0.5
        to_drawing = np.array([[1, 0, left], [0, 1, top], [0, 0, texture.zoom]]) / texture.zoom
        matrix = lens @ (turn @ slab.place + np.outer(shift, slab.weight)) @ to_drawing
        area = canvas[rows, columns]
        piece = cv2.warpPerspective(texture.linear, matrix, area.shape[1::-1], flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
        cv2.copyTo(piece, mask, area)

    def cast(self, canvas, body, turn, body_turn, position, place, strength):
        """Shadow on whatever is behind; many jittered copies make it soft."""
        fall = min(body.gap, 0.14 * body.order)
        away = np.append((LIGHT + self.lamp * 0.34) * fall, fall)
        points = (body.slab.front @ body_turn.T + position + away - place) @ turn.T
        seen = self.window(split(points, body.slab.sizes))
        if seen is None:
            return
        (rows, columns), mask = seen
        area = canvas[rows, columns]
        cv2.copyTo(cv2.multiply(area, (1 - strength,) * 4), mask, area)

    def slab(self, canvas, slab, turn, shift, relief):
        front = slab.front @ turn.T + shift
        depth = slab.back(relief)
        back = depth @ turn.T + shift
        if front[:, 2].max() < NEAR and back[:, 2].max() < NEAR:
            return
        starts = front[slab.walls[:, 0]]
        normals = slab.wall_normals(depth) @ turn.T
        visible = np.flatnonzero(np.einsum("ij,ij->i", normals, starts) < 0)
        if len(visible):
            middle = starts[visible] + front[slab.walls[visible, 1]] + back[slab.walls[visible, 0]]
            for i in visible[np.argsort(-np.linalg.norm(middle, axis=1))]:
                a, b = slab.walls[i]
                self.fill(canvas, [np.array([front[a], front[b], back[b], back[a]])], slab.wall_ink[i])
        facing = turn @ slab.normal
        if isinstance(slab, Floor):
            if facing @ front[0] >= 0:
                return  # from below the ground is not in the way
            self.fill(canvas, [slab.apron @ turn.T + shift], slab.ink)
        if facing @ front[0] < 0:
            if slab.texture is not None:
                self.paste(canvas, slab, turn, shift, front)
            else:
                self.fill(canvas, split(front, slab.sizes), slab.ink)
            for child in slab.children:
                self.slab(canvas, child, turn, shift, relief)
        elif facing @ back[0] > 0 and slab.two_sided:
            self.paste(canvas, slab, turn, shift, back)
        elif facing @ back[0] > 0:
            self.fill(canvas, split(back, slab.sizes), slab.back_ink)

    # -- the world -----------------------------------------------------------

    def world(self, canvas, turn, place, moment):
        """Draw one copy of the drawing; through the doorway draw the next."""
        canvas[:] = self.sky
        door = self.scene.doorway if self.loop else None
        opened = door is not None and moment > door["opens"]
        relief = float(smoothstep(abs(moment) / self.rise))
        for body, body_turn, position in self.in_order(place, moment):
            total, shift = turn @ body_turn, turn @ (position - place)
            if body.shadow * relief > 0.01 and not body.lying and not body.far and not isinstance(body, Piece):
                self.cast(canvas, body, turn, body_turn, position, place, body.shadow * relief)
            if opened and body is door["body"]:
                front = door["contour"] @ total.T + shift
                normal = total @ [0, 0, 1.0]
                # Right at the opening the camera already counts as inside, or
                # the lens would cut the opening away for a frame or two.
                in_front = normal @ front[0] > 4 * NEAR
                behind = front + normal * door["depth"]
                past = normal @ behind[0] <= NEAR
                inside = np.empty_like(canvas) if in_front else canvas
                self.world(inside, turn, place - self.camera.shift, moment - self.length)
                if past:
                    return
                if in_front:
                    mask = np.zeros(canvas.shape[:2], np.uint8)
                    self.fill(mask, [front], 255)
                    cv2.copyTo(inside, mask, canvas)
            self.slab(canvas, body.slab, total, shift, relief)

    def in_order(self, place, moment):
        """Bodies from far to near. Fragments are sorted by real distance."""
        fragments, waiting = [], None
        for body in self.scene.bodies:
            if not body.since <= moment < body.until:
                continue
            item = (body, *body.pose(moment))
            if isinstance(body, Piece):
                fragments.append((np.linalg.norm(item[2] - place) - body.lift, item))
                waiting = body.order
                continue
            if fragments and body.order < waiting:
                yield from (f[1] for f in sorted(fragments, key=lambda f: -f[0]))
                fragments = []
            yield item
        yield from (f[1] for f in sorted(fragments, key=lambda f: -f[0]))

    def moment(self, canvas, t, jitter):
        self.jitter = jitter
        self.lamp = 2 * np.array([(jitter[0] + 0.5) * 7 % 1, (jitter[1] + 0.5) * 11 % 1]) - 1
        turn, place = self.camera.pose(t)
        self.world(canvas, turn, place, t)

    def samples_for(self, t, least, most):
        """More samples when something near the lens moves fast."""
        span = self.shutter / self.fps
        self.jitter = (0, 0)
        ends = []
        for moment in (t - span / 2, t + span / 2):
            turn, place = self.camera.pose(moment)
            points, copies = [], [(place, moment, t)]
            if self.loop:
                copies.append((place - self.camera.shift, moment - self.length, t - self.length))
            for where, when, now in copies:
                for body in self.scene.bodies:
                    if body.far or body.lying or not body.since <= now < body.until:
                        continue
                    body_turn, position = body.pose(when)
                    points.append(body.slab.front @ (turn @ body_turn).T + turn @ (position - where))
            if not points:
                return least
            ends.append(np.concatenate(points))
        seen = (ends[0][:, 2] > 0.08) & (ends[1][:, 2] > 0.08)
        a, b = self.project(ends[0][seen]), self.project(ends[1][seen])
        on_screen = ((a > -200) & (a < np.array(self.size) + 200)).all(axis=1)
        if not on_screen.any():
            return least
        distance = np.linalg.norm(a - b, axis=1)[on_screen].max()
        return int(np.clip(distance / 2.2, least, most))

    def frame(self, number, least=16, most=56):
        """One finished frame as RGB uint8."""
        t = number / self.fps
        count = self.samples_for(t, least, most)
        total = np.zeros((self.size[1], self.size[0], 3), np.float32)
        canvas = np.empty((self.size[1], self.size[0], 3), np.uint16)
        for k in range(count):
            when = t + ((k + 0.5) / count - 0.5) * self.shutter / self.fps
            self.moment(canvas, when, (halton(k + 1, 2) - 0.5, halton(k + 1, 3) - 0.5))
            cv2.accumulate(canvas, total)
        return np.round(to_screen(total / count)).astype(np.uint8)


def prepare(slab):
    """Turn colours into the numbers the canvas uses."""
    if slab.texture is not None and not hasattr(slab.texture, "linear"):
        slab.texture.linear = to_linear(np.arange(256)).round().astype(np.uint16)[slab.texture.image]
    slab.ink = tuple(to_linear(slab.colour))
    slab.back_ink = tuple(to_linear(slab.wall_colours.min(axis=0)))
    slab.wall_ink = [tuple(c) for c in to_linear(slab.wall_colours)]
    for child in slab.children:
        prepare(child)


def split(points, sizes):
    return [points] if len(sizes) == 1 else np.split(points, np.cumsum(sizes)[:-1])


def clip_near(polygon):
    """Cut off the part of a polygon that is behind the lens."""
    return clip(polygon, polygon[:, 2] - NEAR)


def clip_sides(polygon):
    """Cut off what lies far outside the frame on each of its four sides."""
    for axis in (0, 1):
        for sign in (1, -1):
            if len(polygon):
                polygon = clip(polygon, 6 * polygon[:, 2] + sign * polygon[:, axis])
    return polygon


def clip(polygon, side):
    """The part of a polygon where `side` is not negative."""
    result = []
    for a, b, u, v in zip(polygon, np.roll(polygon, -1, axis=0), side, np.roll(side, -1)):
        if u >= 0:
            result.append(a)
        if (u >= 0) != (v >= 0):
            result.append(a + (b - a) * u / (u - v))
    return np.array(result).reshape(-1, 3)


def halton(index, base):
    value, step = 0.0, 1.0
    while index:
        step /= base
        value += step * (index % base)
        index //= base
    return value


_painter = None


def start_worker(painter):
    global _painter
    cv2.setNumThreads(1)
    _painter = painter


def work(task):
    number, least, most = task
    return _painter.frame(number, least, most)


def encoder(path, size, fps, quality):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-pix_fmt", "yuv420p",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(quality), "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--preview", action="store_true", help="small, 30 fps, quick")
    parser.add_argument("--at", type=float, nargs="*", help="only these seconds, as one contact sheet image")
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    plan = json.loads(options.plan.read_text("utf-8"))
    folder = options.plan.resolve().parent
    scale = 1.0
    if options.preview:
        scale, plan["frame"]["fps"] = 1 / 3, 30
    if options.at:
        painter = Painter(plan, folder, scale if options.preview else 0.4)
        shots = [painter.frame(round(t * painter.fps), 9, 20) for t in options.at]
        rows = [np.hstack(shots[i:i + 6] + [np.zeros_like(shots[0])] * (6 - len(shots[i:i + 6])) if len(shots) > 6 else shots)
                for i in range(0, len(shots), 6)]
        cv2.imwrite(str(options.output), np.vstack(rows)[..., ::-1])
        return
    fps = plan["frame"].get("fps", 60)
    count = round(plan["seconds"] * fps)
    quality = (6, 14) if options.preview else (16, 56)
    size = tuple(int(round(v * scale / 2)) * 2 for v in plan["frame"]["size"])
    began = time.time()
    painter = Painter(plan, folder, scale)  # a mistake in the plan has to show up here, not in every worker
    output = encoder(options.output, size, fps, 20 if options.preview else 14)
    with multiprocessing.get_context("spawn").Pool(options.workers, start_worker, (painter,)) as pool:
        for number, frame in enumerate(pool.imap(work, [(i, *quality) for i in range(count)], chunksize=2)):
            output.stdin.write(frame.tobytes())
            if number % 60 == 0:
                print(f"{number}/{count} frames, {time.time() - began:.0f} s", file=sys.stderr, flush=True)
    output.stdin.close()
    if output.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{options.output}: {count} frames in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
