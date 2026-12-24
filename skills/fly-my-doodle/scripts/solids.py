"""Things in space: boards cut out of the drawing.

A point drawn at (x, y) and placed at depth z goes to

    X = (x - centre_x) / view_width * z
    Y = (y - centre_y) / view_width * z
    Z = z

so from the starting point of the camera all the layers fall back into the
original drawing, whatever their depths are.
"""
import cv2
import numpy as np


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def rotation(vector):
    """Rotation matrix from an (x, y, z) rotation vector in degrees."""
    return cv2.Rodrigues(np.radians(np.asarray(vector, np.float64)))[0]


class View:
    """How the starting frame looks at the drawing."""

    def __init__(self, centre, width):
        self.centre, self.width = np.asarray(centre, np.float64), float(width)
        self.rays = np.array([[1, 0, -self.centre[0]], [0, 1, -self.centre[1]], [0, 0, self.width]]) / self.width

    def place(self, points, depth):
        flat = (np.asarray(points, np.float64).reshape(-1, 2) - self.centre) / self.width * depth
        return np.column_stack([flat, np.full(len(flat), float(depth))])


class Curve:
    """Smooth curve through (time, value) keys; straight beyond the ends."""

    def __init__(self, times, values):
        t = np.asarray(times, np.float64)
        v = np.asarray(values, np.float64).reshape(len(t), -1)
        n, h = len(t), np.diff(t)
        system, right = np.eye(n), np.zeros((n, v.shape[1]))
        for i in range(1, n - 1):
            system[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            right[i] = 6 * ((v[i + 1] - v[i]) / h[i] - (v[i] - v[i - 1]) / h[i - 1])
        self.t, self.v, self.h = t, v, h
        self.m = np.linalg.solve(system, right)

    def __call__(self, x):
        x = np.atleast_1d(np.asarray(x, np.float64))
        inside = np.clip(x, self.t[0], self.t[-1])
        i = np.clip(np.searchsorted(self.t, inside, side="right") - 1, 0, len(self.h) - 1)
        h = self.h[i][:, None]
        a = (self.t[i + 1] - inside)[:, None]
        b = (inside - self.t[i])[:, None]
        m0, m1, v0, v1 = self.m[i], self.m[i + 1], self.v[i], self.v[i + 1]
        value = (m0 * a ** 3 + m1 * b ** 3) / (6 * h) + (v0 / h - m0 * h / 6) * a + (v1 / h - m1 * h / 6) * b
        slope = (m1 * b ** 2 - m0 * a ** 2) / (2 * h) + (v1 - v0) / h - (m1 - m0) * h / 6
        return value + slope * (x - inside)[:, None]


# ---------------------------------------------------------------------- boards

class Slab:
    """A flat shape cut out of thick board: a face, side walls, raised details.

    `flat` is the back edge along the lines of sight of the starting frame, so
    no wall can be seen there and the picture is exactly the drawing. `deep` is
    the back edge of real, straight-cut board. The renderer blends from one to
    the other: the relief grows out of the paper when the flight begins.
    """

    def __init__(self, contours, colour, shade, depth, thickness, view, texture=None, funnel=None):
        """`contours` is a list of (points, is_hole); colours are RGB 0-255.

        `colour` and `shade` may also be functions of points of the outline,
        for walls that take their colour from the picture beside them.
        """
        self.children, self.texture = [], texture
        self.two_sided = False  # the picture shows on the back as well
        fronts, flats, deeps, walls, paints, shades = [], [], [], [], [], []
        start = 0
        for points, is_hole in contours:
            points = oriented(np.asarray(points, np.float64), clockwise=not is_hole)
            n = len(points)
            front = view.place(points, depth)
            deep = front + [0, 0, max(thickness, 1e-6)]
            flat = view.place(points, deep[0, 2])
            if is_hole and funnel:  # walls of a doorway: it gets narrower inside
                middle = deep[:, :2].mean(axis=0)
                deep[:, :2] = middle + (deep[:, :2] - middle) * funnel
                flat = deep
            fronts.append(front)
            flats.append(flat)
            deeps.append(deep)
            walls.append(np.stack([np.arange(n), np.roll(np.arange(n), -1)], axis=1) + start)
            halfway = (points + np.roll(points, -1, axis=0)) / 2
            paints.append(colour(halfway) if callable(colour) else np.tile(np.float64(colour), (n, 1)))
            shades.append(shade(halfway) if callable(shade) else np.tile(np.float64(shade), (n, 1)))
            start += n
        self.sizes = [len(c) for c in fronts]
        self.front, self.walls = np.concatenate(fronts), np.concatenate(walls)
        self.flat, self.deep = np.concatenate(flats), np.concatenate(deeps)
        paints, shades = np.concatenate(paints), np.concatenate(shades)
        self.colour = paints.mean(axis=0) if callable(colour) else np.float64(colour)
        self.shade = shades.mean(axis=0)
        # Walls that look up are lit, walls that look down stay in the shade.
        side = self.wall_normals(self.deep)
        light = np.clip(0.5 - 0.5 * (side @ np.array([0.35, 0.94, 0])), 0, 1)[:, None]
        self.wall_colours = shades * (1 - 0.4 * light) + paints * 0.4 * light
        # Drawing pixel (x, y) lands at place @ (x, y, 1) / (weight @ (x, y, 1)).
        self.place = view.rays * depth
        self.weight = np.array([0.0, 0.0, 1.0])
        self.normal = np.array([0.0, 0.0, -1.0])

    def back(self, relief):
        return self.flat + (self.deep - self.flat) * relief

    def wall_normals(self, back):
        a, b = self.walls.T
        normal = np.cross(self.front[b] - self.front[a], back[a] - self.front[a])
        return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)

    def moved(self, offset):
        self.front, self.flat, self.deep = self.front + offset, self.flat + offset, self.deep + offset
        self.place = self.place + np.outer(offset, self.weight)
        for child in self.children:
            child.moved(offset)
        return self

    def add(self, child):
        self.children.append(child)
        return self


class Floor(Slab):
    """Ground drawn in perspective, laid down flat.

    Every pixel goes to the place where its line of sight meets the ground, so
    the starting frame is still the drawing, but the camera flies over a real
    plane. `horizon` is the height on the sheet where the ground would end.
    """

    def __init__(self, line, horizon, depth, colour, view, texture, near):
        """`line` is the far border, `depth` its distance, `near` the lowest
        drawn point; closer than that the ground goes on in one even colour."""
        self.children, self.texture, self.two_sided = [], texture, False
        line = np.asarray(line, np.float64)
        drop = (line[:, 1].mean() - horizon) / view.width
        # The plane: normal @ point = 1.
        normal = np.array([0, 1, -(horizon - view.centre[1]) / view.width]) / (drop * depth)
        self.weight, self.place = normal @ view.rays, view.rays.copy()
        wide = 60 * view.width
        edge = np.vstack([[line[0] - [wide, 0]], line, [line[-1] + [wide, 0]]])
        border = np.array([[wide, near], [-wide, near]]) + [view.centre[0], 0]
        self.front = np.vstack([self.lay(edge), self.lay(border)])
        self.apron = None
        z = self.lay(border)[0, 2]
        corners = np.array([[-90, 0, z], [90, 0, z], [90, 0, -60], [-90, 0, -60]], np.float64) * [1, 1, 1]
        corners[:, 1] = (1 - corners[:, 2] * normal[2]) / normal[1]
        self.apron = corners
        self.normal = -normal / np.linalg.norm(normal)
        self.sizes, self.walls = [len(self.front)], np.zeros((0, 2), int)
        self.flat = self.deep = self.front
        self.colour = self.shade = np.float64(colour)
        self.wall_colours = np.float64(colour)[None]

    def lay(self, points):
        rays = np.column_stack([points, np.ones(len(points))])
        return (rays @ self.place.T) / (rays @ self.weight)[:, None]

    def moved(self, offset):
        super().moved(offset)
        self.apron = self.apron + offset
        return self


def oriented(points, clockwise=True):
    x, y = points[:, 0], points[:, 1]
    area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return points if (area > 0) == clockwise else points[::-1]


class Body:
    """Something that moves as one piece."""

    def __init__(self, name, slab, pivot, order, motion=()):
        self.name, self.order = name, order
        self.pivot = np.asarray(pivot, np.float64)
        self.slab = slab.moved(-self.pivot)
        self.motion = list(motion)
        self.since, self.until = -np.inf, np.inf  # when it exists
        self.far = False  # the backdrop: casts no shadow, passes nobody
        self.lying = isinstance(slab, Floor)
        self.limits = []  # edges that must stay out of sight
        self.owner = None  # another body that carries this one along

    def pose(self, time):
        """(rotation, position) at a time; at time 0 it is where it was drawn."""
        turn, position = self.own_pose(time)
        if self.owner is not None:
            carried, place = self.owner.pose(time)
            turn, position = carried @ turn, place + carried @ (position - self.owner.pivot)
        return turn, position

    def own_pose(self, time):
        turn, position = np.eye(3), self.pivot.copy()
        for move in self.motion:
            step_turn, step = move(time)
            turn = step_turn @ turn
            position = position + step
        return turn, position


class Piece(Body):
    """A fragment: rides on its parent until it breaks off."""

    def __init__(self, name, slab, pivot, order, parent_pivot, parent_motion, own_motion, lift=0.0):
        super().__init__(name, slab, pivot, order)
        self.parent_pivot, self.parent_motion = np.asarray(parent_pivot, np.float64), list(parent_motion)
        self.arm = self.pivot - self.parent_pivot
        self.own, self.lift = own_motion, lift

    def pose(self, time):
        turn, position = np.eye(3), self.parent_pivot.copy()
        for move in self.parent_motion:
            step_turn, step = move(time)
            turn = step_turn @ turn
            position = position + step
        spin, shift = self.own(time)
        return turn @ spin, position + turn @ (self.arm + shift)
