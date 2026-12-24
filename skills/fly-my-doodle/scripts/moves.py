"""The vocabulary of movement.

Every move gives (rotation, shift) for a time in seconds. Before it starts it
changes nothing, because at time 0 the frame has to be the drawing.

The moves have weight built in: a wind-up before the action, a start that
gathers speed, an overshoot and a settling after it. None of them is the even,
symmetrical ease-in-ease-out that makes an animation look like a slide show.
Sizes are given in frame widths, so 1 is as wide as the picture on the screen.
"""
import numpy as np

from solids import Curve, rotation, smoothstep

STEP = 1 / 480  # of a second, for moves that are worked out step by step


def spring(time, seconds, bounce):
    """0 -> 1, first arriving after `seconds`, shooting past by `bounce`."""
    time = np.maximum(time, 0.0)
    b = min(max(bounce, 0.002), 0.9)
    damping = -np.log(b) / np.hypot(np.pi, np.log(b))
    pace = np.pi / seconds
    decay = damping / np.sqrt(1 - damping ** 2) * pace
    return 1 - np.exp(-decay * time) * (np.cos(pace * time) + decay / pace * np.sin(pace * time))


def act(time, start, seconds=0.45, bounce=0.18, windup=0.12, lead=0.24):
    """0 -> 1 as a living thing does it: back a little, go, too far, settle."""
    ready = -windup * smoothstep((time - start + lead) / lead)
    return ready + (1 + windup) * spring(time - start, seconds, bounce) if time > start else ready


class Turn:
    """Slow turn, degrees per second around x, y, z."""

    def __init__(self, rate, limit=70.0):
        self.rate, self.limit = np.asarray(rate, np.float64), limit
        self.speed = max(np.linalg.norm(self.rate), 1e-9)

    def __call__(self, time):
        angle = self.limit * np.tanh(self.speed * time / self.limit)
        return rotation(self.rate / self.speed * angle), np.zeros(3)


class Sway:
    """Rocking back and forth; `angle` in degrees around x, y, z."""

    def __init__(self, angle, period, shift=(0, 0, 0), phase=0.0):
        self.angle, self.period = np.asarray(angle, np.float64), float(period)
        self.shift, self.phase = np.asarray(shift, np.float64), 2 * np.pi * phase

    def __call__(self, time):
        turn = 2 * np.pi * time / self.period
        wave = np.sin(turn)
        second = np.sin(turn + self.phase) - np.sin(self.phase)  # shift may lag behind the tilt
        return rotation(self.angle * wave), self.shift * second


class Travel:
    """Smooth trip through (time, position) keys, starting from home."""

    def __init__(self, keys, home):
        self.curve = Curve([0.0] + [k[0] for k in keys], [np.zeros(3)] + [np.asarray(k[1]) - home for k in keys])

    def __call__(self, time):
        return np.eye(3), self.curve(time)[0] if time > 0 else self.curve(0)[0]


class Dodge:
    """Turns aside when the camera comes close, as if pushed by the air."""

    def __init__(self, degrees, home, camera, width):
        self.degrees, self.home, self.camera, self.width = degrees, home, camera, width

    def __call__(self, time):
        place = self.camera.place_at(time)
        left = (self.home[2] - place[2]) / self.home[2]  # 1 at the start, 0 when level
        near = float(smoothstep((0.8 - left) / 0.7))
        side = np.sign(self.home[0] - place[0]) or 1.0
        return rotation([0, side * self.degrees * near, side * self.degrees * 0.18 * near]), \
            np.array([side * 0.06 * self.width * near, 0, 0])


class Hinged:
    """Turning around an edge or a corner. `arm`: from the middle to the hinge."""

    def __init__(self, arm, axis):
        self.arm, self.axis = np.asarray(arm, np.float64), np.asarray(axis, np.float64)

    def turned(self, degrees):
        turn = rotation(self.axis * degrees)
        return turn, self.arm - turn @ self.arm


class Swing(Hinged):
    """A door: gives way, flies open, hits the stop and trembles."""

    def __init__(self, start, arm, axis, angle=115, seconds=0.5, bounce=0.14):
        super().__init__(arm, axis)
        self.start, self.angle, self.seconds, self.bounce = start, angle, seconds, bounce

    def __call__(self, time):
        return self.turned(self.angle * act(time, self.start, self.seconds, self.bounce, 0.03, 0.18))


class Topple(Hinged):
    """Falls over like a tree: leans back, hesitates, gathers speed, bounces."""

    def __init__(self, start, arm, axis, angle=88, seconds=0.9, bounce=0.3):
        super().__init__(arm, axis)
        tilt, speed, path = np.radians(1.5), 0.0, []
        limit, hits = np.radians(angle), 0
        while hits < 5 and len(path) < 20000:
            speed += np.sin(max(tilt, 0.02)) * 12 * 0.01
            tilt += speed * 0.01
            if tilt >= limit:
                tilt, speed, hits = limit, -speed * bounce, hits + 1
            path.append(tilt)
        path = np.degrees(np.array(path))
        first = int(np.argmax(path >= angle - 1e-6))
        self.times, self.path = np.arange(len(path)) / max(first, 1) * seconds, path
        self.start = start

    def __call__(self, time):
        t = time - self.start
        lean = 1.5 * smoothstep(t / 0.12) if t < 0.12 else 0.0
        back = -4.0 * smoothstep((t + 0.3) / 0.3) * (1 - smoothstep(t / 0.25))
        fall = np.interp(t, self.times, self.path) if t > 0 else 0.0
        return self.turned(back + max(lean, fall) if t > 0 else back)


class Drop(Hinged):
    """Comes loose, hangs on one corner, then falls spinning."""

    def __init__(self, start, arm, side, width, hang=0.45, gravity=3.2, swing=38):
        super().__init__(arm, [0, 0, side])
        self.start, self.hang, self.width = start, hang, width
        self.gravity, self.swing = gravity * width, swing
        self.last = self.turned(self.angle(hang))
        self.rate = (self.angle(hang) - self.angle(hang - 0.02)) / 0.02 * side
        before = self.turned(self.angle(hang - 0.02))
        self.throw = (self.last[1] - before[1]) / 0.02

    def angle(self, t):
        return self.swing * spring(t, max(self.hang, 0.05) * 0.8, 0.35)

    def __call__(self, time):
        t = time - self.start
        if t <= 0:
            return np.eye(3), np.zeros(3)
        if t < self.hang:
            return self.turned(self.angle(t))
        t -= self.hang
        spin = rotation([26 * t, 14 * t, (self.rate * 0.6 + 60 * np.sign(self.axis[2])) * t])
        fall = self.throw * t + np.array([0, 0.5 * self.gravity * t * t, -0.05 * self.width * t])
        return spin @ self.last[0], self.last[1] + fall


class Launch:
    """Draws back, then shoots away and only gets faster."""

    def __init__(self, start, direction, spin, width, seconds=0.6, windup=0.14):
        self.start, self.seconds, self.windup = start, seconds, windup
        self.direction = np.asarray(direction, np.float64) * width
        self.spin = np.asarray(spin, np.float64)

    def __call__(self, time):
        t = time - self.start
        back = -self.windup * smoothstep((t + 0.32) / 0.32)
        go = back + (max(t, 0.0) / self.seconds) ** 2
        return rotation(self.spin * go), self.direction * go


class Pop:
    """Jumps off the sheet towards the viewer with a little tilt."""

    def __init__(self, start, home, by=0.16, tilt=(-10, 12, 0), seconds=0.4, bounce=0.22):
        self.start, self.seconds, self.bounce = start, seconds, bounce
        self.shift, self.tilt = -np.asarray(home) * by, np.asarray(tilt, np.float64)

    def __call__(self, time):
        go = act(time, self.start, self.seconds, self.bounce, 0.1)
        late = act(time, self.start + 0.07, self.seconds * 1.15, self.bounce * 1.4, 0.0)
        return rotation(self.tilt * late), self.shift * go


class Hop:
    """Crouches, jumps, lands and bounces once more. `by` is where it lands."""

    def __init__(self, start, width, height=0.22, seconds=0.62, tilt=9, by=(0, 0, 0)):
        self.start, self.height, self.seconds, self.tilt = start, height * width, seconds, tilt
        self.by = np.asarray(by, np.float64)

    def __call__(self, time):
        t, s = time - self.start, self.seconds
        crouch = 0.1 * smoothstep((t + 0.26) / 0.26) * (1 - smoothstep(t / 0.1))
        up = 0.0
        for begin, length, high in ((0, s, 1.0), (s, 0.45 * s, 0.2), (1.45 * s, 0.24 * s, 0.05)):
            u = (t - begin) / length
            if 0 < u < 1:
                up += 4 * u * (1 - u) * high
        lean = self.tilt * np.sin(2 * np.pi * np.clip(t / s, 0, 1)) * (0 < t < s)
        return rotation([0, 0, lean]), np.array([0, (crouch - up) * self.height, 0]) + self.by * np.clip(t / s, 0, 1)


class Spin:
    """Whips around its own axis and settles past the end."""

    def __init__(self, start, axis=(0, 1, 0), turns=1.0, seconds=0.7, bounce=0.08):
        self.start, self.seconds, self.bounce = start, seconds, bounce
        self.angle = np.asarray(axis, np.float64) * 360 * turns

    def __call__(self, time):
        return rotation(self.angle * act(time, self.start, self.seconds, self.bounce, 0.05)), np.zeros(3)


class Shake(Hinged):
    """A hit: rings and dies away. The foot of the thing stays where it is."""

    def __init__(self, start, arm, angle=7, seconds=0.8, rate=7.0):
        super().__init__(arm, [0.3, 0, 1])
        self.start, self.angle, self.seconds, self.rate = start, angle, seconds, rate

    def __call__(self, time):
        t = max(time - self.start, 0.0)
        return self.turned(self.angle * np.sin(2 * np.pi * self.rate * t) * np.exp(-4.6 * t / self.seconds))


class Slide:
    """Moves to a new place in one decided push."""

    def __init__(self, start, shift, seconds=0.5, bounce=0.12):
        self.start, self.shift = start, np.asarray(shift, np.float64)
        self.seconds, self.bounce = seconds, bounce

    def __call__(self, time):
        return np.eye(3), self.shift * act(time, self.start, self.seconds, self.bounce, 0.1)


class Shard:
    """A fragment: a hairline crack first, then it flies away for good."""

    def __init__(self, start, direction, spin, gravity=0.0, crack=0.4):
        self.start, self.crack, self.gravity = start, crack, gravity
        self.direction, self.spin = np.asarray(direction, np.float64), np.asarray(spin, np.float64)

    def __call__(self, time):
        before = smoothstep((time - self.start + self.crack) / self.crack) * 0.035
        after = max(time - self.start, 0.0)
        go = before + after - 0.16 * (1 - np.exp(-after / 0.16))
        fall = np.array([0, 0.5 * self.gravity * after ** 2, 0])
        return rotation(self.spin * go), self.direction * go + fall


HINGES = {  # side: (which way from the middle, axis for falling away from the viewer)
    "left": ((-1, 0), (0, 1, 0)), "right": ((1, 0), (0, -1, 0)),
    "top": ((0, -1), (-1, 0, 0)), "bottom": ((0, 1), (1, 0, 0)),
}


def make_move(order, home, half, width, view):
    """One entry of a layer's "act" list -> a move.

    `half` is half the width and height of the thing in space, `width` is the
    width of the frame at its depth.
    """
    o = dict(order)
    kind, start = o.pop("do", None), float(o.pop("t", 1.0))
    if kind == "topple":
        side = o.pop("side", "right")
        if side in ("left", "right"):  # sideways, around a bottom corner
            sign = 1 if side == "right" else -1
            return Topple(start, [sign * half[0] * 0.6, half[1], 0], [0, 0, sign], **o)
        sign = 1 if side == "back" else -1
        return Topple(start, [0, half[1], 0], [sign, 0, 0], **o)
    if kind == "drop":
        sign = 1 if o.pop("side", "right") == "right" else -1
        return Drop(start, [-sign * half[0] * 0.8, -half[1] * 0.8, 0], -sign, width, **o)
    if kind == "launch":
        return Launch(start, o.pop("to", [0.6, -0.8, -0.3]), o.pop("spin", [0, 0, 90]), width, **o)
    if kind == "pop":
        return Pop(start, home, **o)
    if kind == "hop":
        by = np.asarray(o.pop("by", [0, 0]), np.float64) / view.width * home[2]
        return Hop(start, width, by=[*by, 0], **o)
    if kind == "spin":
        return Spin(start, **o)
    if kind == "shake":
        (sx, sy), _ = HINGES[o.pop("side", "bottom")]
        return Shake(start, [sx * half[0], sy * half[1], 0], **o)
    if kind == "slide":
        by = np.asarray(o.pop("by", [0, 0]), np.float64) / view.width * home[2]
        return Slide(start, [*by, o.pop("closer", 0.0) * -home[2]], **o)
    raise ValueError(f"unknown move '{kind}'")


MOVES = ("topple", "drop", "launch", "pop", "hop", "spin", "shake", "slide")
