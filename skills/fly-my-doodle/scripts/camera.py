"""The flight path: one smooth curve through the points named in the plan."""
import numpy as np

from solids import Curve, rotation, smoothstep


class Camera:
    """Position and direction of the camera for any moment of the flight.

    With a loop the path is periodic: the end of one flight is the start of
    the next one, seen from inside the doorway. Without a loop the camera
    starts and ends in motion, it never stops dead.

    There are two ways of looking. Normally the camera looks along its path
    into the picture. With "tilt" in the points it flies low over the sheet as
    over a landscape, and turns its head where it goes (maps, diagrams). There
    a point is named by "over" (what is right below the camera) or by "at"
    (what is in the middle of the frame; the camera itself hangs back).
    """
    STEP = 1 / 240

    def __init__(self, plan, view):
        path = plan["camera"]
        self.view, self.length = view, float(plan["seconds"])
        self.loop = plan.get("loop", True)
        keys = path["through"]
        over_sheet = any(key.get("tilt") for key in keys)
        sheet = [np.mean(layer["depth"]) for layer in plan["layers"] if "break" in layer or not self.loop]
        sheet = max(sheet) if over_sheet and sheet else None
        points = [np.zeros(3)]
        for key in keys:
            spot = key.get("over", key.get("at"))
            if spot is None or ("at" in key and sheet is None):
                raise SystemExit("plan: every point of the camera needs 'over' ('at' works only together with 'tilt')")
            point = view.place([spot], key["depth"])[0]
            if sheet is not None:  # straight above that place of the sheet
                point[:2] = view.place([spot], sheet)[0, :2]
            points.append(point)
        points = np.array(points)
        pace = [path.get("start_pace", 1.0)] + [key.get("pace", 1.0) for key in keys]
        tilt = [0.0] + [key.get("tilt", 0.0) for key in keys]
        goals, back = points.copy(), np.zeros_like(points)
        hanging = [i + 1 for i, key in enumerate(keys) if "at" in key]
        for _ in range(4 if hanging else 1):  # how far to hang back depends on where the camera looks
            moments = self.fly(path, goals + back, list(pace), list(tilt))
            for i in hanging:
                pitch, _, _, heading = np.radians([np.interp(moments[i], self.time, a) for a in self.angles.T])
                reach = (sheet - goals[i, 2]) * np.tan(min(pitch, 1.2))
                back[i, :2] = -np.sin(heading) * reach, np.cos(heading) * reach

    def fly(self, path, points, pace, tilt):
        """Smooth curve through the points. Returns the time at every point."""
        n = len(points) - 1
        self.shift = points[-1] - points[0]
        if self.loop:
            # Repeat the path before and after itself, so the seam is as smooth
            # as any other place of the curve.
            pace[-1], tilt[-1] = pace[0], tilt[0]
            rounds = range(-2, 4)
            keys = np.array([points[i] + r * self.shift for r in rounds for i in range(n)])
            paces, tilts = ([v[i] for r in rounds for i in range(n)] for v in (pace, tilt))
            first, last = 2 * n, 3 * n
        else:
            keys, paces, tilts, first, last = points, pace, tilt, 0, n
        chord = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(keys, axis=0), axis=1), 1e-3) ** 0.6)]
        curve = Curve(chord, keys)
        start, end = chord[first], chord[last]
        period = end - start
        u = np.linspace(start - period, end + period, 24001)
        place = curve(u)
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(place, axis=0), axis=1))]
        width = int(0.055 * period / (u[1] - u[0]))
        speed = np.exp(blur(np.log(np.interp(u, chord, paces)), width))
        clock = np.r_[0, np.cumsum(np.diff(way) * 2 / (speed[1:] + speed[:-1]))]
        t0, t1 = np.interp([start, end], u, clock)
        clock = (clock - t0) / (t1 - t0) * self.length
        self.time = np.arange(-0.9 * self.length, 1.9 * self.length, self.STEP)
        self.place = np.stack([along(self.time, clock, place[:, c]) for c in range(3)], axis=1)
        self.place = np.stack([blur(self.place[:, c], 6) for c in range(3)], axis=1)
        self.origin = np.array([np.interp(0.0, self.time, self.place[:, c]) for c in range(3)])
        self.tilt = np.interp(np.interp(self.time, clock, u), chord, tilts)
        self.direct(path)
        return np.interp(chord[first:last + 1], u, clock)

    def place_at(self, time):
        return np.array([np.interp(time, self.time, self.place[:, c]) for c in range(3)]) - self.origin

    def direct(self, path):
        """Look a little ahead along the path and lean into the turns."""
        ahead = int(path.get("look_ahead", 0.6) / self.STEP)
        forward = np.roll(self.place, -ahead, axis=0) - self.place
        forward[-ahead:] = forward[-ahead - 1]
        smooth = int(0.16 / self.STEP)
        over = np.abs(self.tilt).max() > 0
        most = path.get("most_bank", 24.0)
        if over:
            # Averaged as an arrow, not as an angle: where the camera only
            # rises or dives, the direction it goes next decides.
            east, north = (blur(v, 2 * smooth) for v in (forward[:, 0], -forward[:, 1]))
            heading = np.degrees(np.unwrap(np.arctan2(east, north)))
            heading -= 360 * np.round(np.interp(self.length / 2, self.time, heading) / 360)
            tilt = blur(self.tilt, 2 * smooth)
            # (almost straight down there is no direction to follow)
            weight = smoothstep((tilt - 3) / 27) * path.get("follow", 1.0)
            heading, pitch, yaw = heading * weight, tilt, np.zeros_like(tilt)
            turning = heading
        else:
            follow = path.get("follow", 0.8)
            yaw = np.degrees(np.arctan2(forward[:, 0], np.maximum(forward[:, 2], 1e-6))) * follow
            pitch = np.degrees(np.arctan2(-forward[:, 1], np.maximum(forward[:, 2], 1e-6))) * follow
            yaw, pitch, heading = blur(yaw, smooth), blur(pitch, smooth), np.zeros_like(yaw)
            turning = yaw
        roll = blur(np.gradient(turning, self.STEP), smooth) * path.get("bank", 0.6)
        roll = most * np.tanh(roll / most)
        # At the seam the camera looks exactly straight: there the drawing has
        # to be the drawing.
        phase = (self.time + self.length / 2) % self.length - self.length / 2 if self.loop else self.time
        seam = 1 - smoothstep(np.abs(phase) / path.get("settle", 1.1))
        nearest = np.round(self.time / self.length) * self.length if self.loop else np.zeros_like(self.time)
        self.angles = np.stack([a - np.interp(nearest, self.time, a) * seam for a in (pitch, yaw, roll, heading)], axis=1)

    def pose(self, time):
        """(rotation world->camera, camera position) at a time in seconds."""
        pitch, yaw, roll, heading = (np.interp(time, self.time, self.angles[:, c]) for c in range(4))
        world_from_camera = rotation([0, 0, heading]) @ rotation([0, yaw, 0]) @ rotation([pitch, 0, 0]) @ rotation([0, 0, roll])
        return world_from_camera.T, self.place_at(time)


def along(time, clock, values):
    """Interpolate, and go straight on beyond both ends."""
    result = np.interp(time, clock, values)
    for end, near, side in ((0, 1, time < clock[0]), (-1, -2, time > clock[-1])):
        slope = (values[near] - values[end]) / (clock[near] - clock[end])
        result[side] = values[end] + slope * (time[side] - clock[end])
    return result


def blur(values, sigma):
    """Gaussian smoothing that keeps the slope at both ends."""
    if sigma < 1:
        return values
    x = np.arange(-4 * sigma, 4 * sigma + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    left = 2 * values[0] - values[1:4 * sigma + 1][::-1]
    right = 2 * values[-1] - values[-4 * sigma - 1:-1][::-1]
    return np.convolve(np.r_[left, values, right], kernel, mode="valid")
