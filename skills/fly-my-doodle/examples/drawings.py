"""Practice drawings made by code: python3 drawings.py folder [name ...]

Six very different pictures (ink, wax crayon, line map, flat poster,
watercolour and a photo of a diagram), so that you can try the skill without
files that belong to anybody. The example plan of each drawing is put next to
it. The photo has to be straightened first:

    python3 ../scripts/flatten.py folder/diagram-photo.png folder/diagram.png
"""
import pathlib
import shutil
import sys

import cv2
import numpy as np


# ------------------------------------------------------------------- helpers

def noise(random, height, width, cell):
    """Soft random relief from 0 to 1 with spots about `cell` pixels wide."""
    small = random.random((int(height / cell) + 3, int(width / cell) + 3)).astype(np.float32)
    big = cv2.resize(small, (width + int(cell), height + int(cell)), interpolation=cv2.INTER_CUBIC)
    return np.clip(big[:height, :width], 0, 1)


def paper(random, height, width, colour, grain=5.0):
    sheet = np.float32(colour) + np.zeros((height, width, 3), np.float32)
    texture = (noise(random, height, width, 2.2) - 0.5) + 0.8 * (noise(random, height, width, 7) - 0.5)
    return sheet + texture[..., None] * grain


def curve(points, closed=False, steps=14):
    """Smooth line through points (Catmull-Rom)."""
    p = np.float64(points)
    p = np.vstack([p[-1], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    parts = [0.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
             for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    return np.vstack(parts + ([] if closed else [p[-2:-1]]))


def circle(x, y, r, count=48):
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.stack([x + r * np.cos(a), y + r * np.sin(a)], axis=1)


def dense(points, step=4.0, closed=False):
    p = np.float64(points)
    if closed:
        p = np.vstack([p, p[:1]])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.linspace(0, length[-1], max(2, int(length[-1] / step)))
    return np.stack([np.interp(at, length, p[:, k]) for k in (0, 1)], axis=1)


def fill(mask, points, value=255):
    cv2.fillPoly(mask, [np.int32(np.round(np.float64(points) * 16))], value, cv2.LINE_AA, 4)
    return mask


# ----------------------------------------------------------------- ink sketch

class Ink:
    """A shaky dip pen on cream paper."""

    def __init__(self, width, height, seed):
        self.random = np.random.default_rng(seed)
        self.size = (height, width)
        self.sheet = paper(self.random, height, width, (246, 243, 234), 4)
        self.ink = np.zeros((height * 2, width * 2), np.uint8)

    def line(self, points, thick=3.2, closed=False, shake=1.6):
        p = dense(points, 5, closed)
        n = len(p)
        for k in (0, 1):
            wobble = np.interp(np.arange(n), np.arange(0, n + 9, 9), self.random.normal(0, 1, len(np.arange(0, n + 9, 9))))
            p[:, k] += wobble * shake
        press = 0.75 + 0.5 * np.interp(np.arange(n), np.arange(0, n + 14, 14), self.random.random(len(np.arange(0, n + 14, 14))))
        for a, b, w in zip(p, p[1:], press):
            cv2.line(self.ink, tuple(np.int32(a * 32)), tuple(np.int32(b * 32)), 255, max(1, round(thick * 2 * w)), cv2.LINE_AA, 4)

    def white(self, points):
        """Clear a shape, so that it stands in front of what is behind it."""
        fill(self.ink, np.float64(points) * 2, 0)

    def shape(self, points, thick=3.4):
        self.white(points)
        self.line(points, thick, closed=True)

    def hatch(self, points, angle=60, gap=11, thick=1.7):
        """Parallel strokes inside a shape."""
        p = np.float64(points)
        mask = fill(np.zeros(self.ink.shape, np.uint8), p * 2)
        keep = self.ink.copy()
        self.ink[:] = 0
        a = np.radians(angle)
        along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        middle, reach = p.mean(axis=0), np.linalg.norm(np.ptp(p, axis=0)) / 2 + 10
        for s in np.arange(-reach, reach, gap):
            r = self.random.uniform(-6, 6, 2)
            self.line([middle + across * s - along * (reach + r[0]), middle + across * s + along * (reach + r[1])], thick, shake=0.8)
        self.ink = np.maximum(keep, np.minimum(self.ink, mask))

    def finish(self):
        ink = cv2.resize(self.ink, self.size[::-1], interpolation=cv2.INTER_AREA)[..., None] / 255.0
        return self.sheet * (1 - ink) + np.float32((28, 26, 32)) * ink


def ink_town():
    """Crooked houses, a lamp, a cat and a sleeping moon."""
    pen = Ink(1500, 1500, 3)
    r = pen.random
    pen.shape(circle(800, 370, 165), 4)                                       # moon
    for x in (735, 855):
        pen.line(curve([(x - 32, 345), (x, 367), (x + 32, 345)]), 4)
    pen.line(curve([(740, 430), (800, 466), (866, 424)]), 4)
    pen.line(curve([(800, 370), (818, 402), (796, 410)]), 3)
    for x, y in ((560, 200), (1060, 180), (620, 470), (1010, 520), (470, 360), (930, 110)):
        for a in (0, 60, 120):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * 17
            pen.line([np.array([x, y]) - d, np.array([x, y]) + d], 2.6, shake=0.5)
    for x, y, s in ((590, 330, 1.0), (1040, 400, 0.8)):                       # clouds
        cloud = curve(np.array([(-90, 20), (-70, -22), (-25, -30), (10, -55), (55, -32), (92, -8), (84, 28), (0, 34)]) * s + (x, y), True)
        pen.shape(cloud, 3.2)
    row = [(430, 760, 130), (560, 800, 110), (670, 735, 120), (790, 790, 130), (920, 750, 120), (1040, 800, 130)]
    for i, (x, y, w) in enumerate(row):                                       # far houses
        tall = 90 + 30 * (i % 3)
        body = [(x, 1130), (x, y), (x + w / 2, y - tall), (x + w, y), (x + w, 1130)]
        pen.shape(body)
        pen.line([(x - 8, y), (x + w + 8, y)], 3)
        for wx in (0.28, 0.7):
            window = np.array([(-13, 0), (13, 0), (13, 34), (-13, 34)]) + (x + w * wx, y + 42)
            pen.shape(window, 2.6)
            pen.hatch(window, 50, 7, 1.6)
        if i % 2:
            pen.hatch([(x + 4, y), (x + w / 2, y - tall), (x + w - 4, y)], 75, 9)
    ground = [(0, 1500), (0, 1130), (400, 1105), (800, 1090), (1200, 1108), (1500, 1130), (1500, 1500)]
    pen.shape(ground, 4)
    for x in range(-500, 2100, 170):                                          # paving
        pen.line([(800 + (x - 800) * 0.22, 1110), (x, 1500)], 2.0)
    for y in (1150, 1205, 1285, 1390):
        pen.line([(0, y + 14), (800, y), (1500, y + 14)], 2.0)
    left = [(-40, 1540), (-40, 420), (150, 170), (395, 440), (372, 1540)]     # near houses
    right = [(1120, 1540), (1098, 520), (1320, 260), (1540, 470), (1540, 1540)]
    for house, top in ((left, 470), (right, 560)):
        pen.shape(house, 5)
        pen.line([house[1], house[3]], 4)
        pen.hatch(house[1:4], 68, 13, 2.2)
        x0, x1 = max(house[1][0], 0) + 55, min(house[3][0], 1500) - 110
        for x in (x0, x1):
            for y in (top + 60, top + 300, top + 540):
                w = np.array([(0, 0), (62, -4), (64, 104), (-2, 106)]) + (x, y)
                pen.shape(w, 3.6)
                pen.line([w[0] + (31, 0), w[3] + (33, 0)], 2.6)
                pen.line([w[0] + (0, 50), w[1] + (0, 50)], 2.6)
                if r.random() < 0.6:
                    pen.hatch(w, 40, 8)
    cat = curve([(1280, 300), (1276, 250), (1296, 212), (1282, 188), (1290, 160), (1320, 154), (1350, 160), (1358, 188),
                 (1344, 212), (1366, 250), (1362, 300), (1320, 306)], True)
    fill(pen.ink, cat * 2)
    for ear in ([(1284, 176), (1280, 130), (1312, 156)], [(1356, 176), (1360, 130), (1328, 156)]):
        fill(pen.ink, np.float64(ear) * 2)
    tail = curve([(1350, 284), (1392, 290), (1424, 268), (1424, 232), (1408, 214)])
    cv2.polylines(pen.ink, [np.int32(tail * 2)], False, 255, 26, cv2.LINE_AA)
    for x in (1306, 1334):
        pen.white(circle(x, 184, 5))
    pole = [(792, 1420), (797, 800), (813, 800), (818, 1420)]                 # street lamp
    pen.shape(pole, 4)
    pen.shape([(752, 1424), (858, 1424), (838, 1390), (772, 1390)], 4)
    lamp = [(765, 700), (845, 700), (828, 802), (782, 802)]
    pen.shape(lamp, 4.4)
    pen.shape([(748, 702), (805, 640), (862, 702)], 4.4)
    pen.hatch([(748, 702), (805, 640), (862, 702)], 20, 8)
    pen.line(circle(805, 750, 18), 3, True)
    return pen.finish()


# ----------------------------------------------------------------- wax crayon

class Crayon:
    """Thick wax on rough paper: the grain of the sheet shows through."""

    def __init__(self, width, height, seed):
        self.random = np.random.default_rng(seed)
        self.sheet = paper(self.random, height, width, (250, 248, 242), 4)
        self.tooth = 0.62 * noise(self.random, height, width, 2.0) + 0.38 * noise(self.random, height, width, 4.5)

    def stroke(self, points, colour, thick=13, press=0.75, shake=2.0, closed=False):
        height, width = self.sheet.shape[:2]
        p = dense(points, 7, closed)
        p += self.random.normal(0, shake * 0.5, p.shape)
        mark = np.zeros((height, width), np.uint8)
        cv2.polylines(mark, [np.int32(np.round(p * 16))], False, 255, int(thick), cv2.LINE_AA, 4)
        self.rub(cv2.GaussianBlur(mark, (0, 0), 1.6) / 255.0, colour, press)

    def rub(self, mark, colour, press):
        cover = np.clip((mark * (0.35 + press) - self.tooth) * 4.5 + 0.35 * mark, 0, 1)[..., None] * 0.94
        self.sheet = self.sheet * (1 - cover) + np.float32(colour) * cover

    def scribble(self, points, colour, angle=70, gap=11, thick=13, press=0.62, slack=6):
        """Fill a shape the way children do: one fast zigzag."""
        height, width = self.sheet.shape[:2]
        p = np.float64(points)
        shape = fill(np.zeros((height, width), np.uint8), p)
        shape = cv2.dilate(shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (slack * 2 + 1,) * 2))
        a = np.radians(angle)
        along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        middle = p.mean(axis=0)
        s, t = (p - middle) @ across, (p - middle) @ along
        mark = np.zeros((height, width), np.uint8)
        zigzag = []
        for i, v in enumerate(np.arange(s.min(), s.max() + gap, gap)):
            end = (t.max() + 8) * (1 if i % 2 else -1)
            zigzag.append(middle + across * (v + self.random.normal(0, 2)) + along * end)
        cv2.polylines(mark, [np.int32(np.round(np.array(zigzag) * 16))], False, 255, int(thick), cv2.LINE_AA, 4)
        mark = np.minimum(mark, shape)
        self.rub(cv2.GaussianBlur(mark, (0, 0), 1.6) / 255.0, colour, press)


def crayon_home():
    """A house with a door, a tree with apples, the sun and flowers."""
    c = Crayon(1200, 1500, 8)
    sky, red, brown, green, leaf = (92, 160, 222), (214, 52, 44), (128, 78, 44), (74, 160, 62), (44, 128, 58)
    yellow, orange, pink, violet, dark = (250, 200, 40), (240, 130, 36), (236, 110, 150), (128, 84, 176), (52, 48, 60)
    for x, y, s in ((330, 210, 1.0), (760, 300, 0.8)):                        # clouds
        cloud = curve(np.array([(-130, 30), (-110, -30), (-40, -48), (20, -80), (90, -44), (140, 0), (110, 46), (0, 52)]) * s + (x, y), True)
        c.scribble(cloud, sky, 20, 13, 12, 0.5)
        c.stroke(cloud, (60, 120, 200), 9, 0.8, closed=True)
    sun = circle(1010, 190, 92)
    for a in np.arange(0, 360, 30):
        d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        c.stroke([np.array([1010, 190]) + d * 118, np.array([1010, 190]) + d * 172], orange, 14, 0.85)
    c.scribble(sun, yellow, 40, 10, 14, 0.8)
    c.stroke(sun, orange, 13, 0.9, closed=True)
    hill = curve([(-60, 1010), (200, 940), (560, 905), (900, 940), (1260, 1000)])
    ground = np.vstack([hill, [(1260, 1560), (-60, 1560)]])
    c.scribble(ground, green, 82, 13, 16, 0.6)
    c.stroke(hill, leaf, 14, 0.85)
    wall = np.array([(420, 1080), (425, 640), (850, 632), (858, 1078)])       # house
    fill_paper(c, np.array([(420, 1080), (425, 640), (380, 650), (636, 390), (900, 640), (850, 632), (858, 1078)]))
    c.scribble(wall, (250, 214, 130), 8, 13, 15, 0.62)
    c.stroke(wall, brown, 13, 0.9, closed=True)
    roof = np.array([(372, 652), (636, 392), (906, 640)])
    c.scribble(roof, red, 62, 11, 14, 0.75)
    c.stroke(roof, (150, 30, 30), 13, 0.9, closed=True)
    door = np.array([(585, 1078), (588, 800), (714, 798), (718, 1078)])
    fill_paper(c, door)
    c.scribble(door, violet, 88, 11, 14, 0.8)
    c.stroke(door, dark, 11, 0.95, closed=True)
    c.stroke(circle(692, 945, 8), yellow, 12, 1.0, closed=True)
    for x in (478, 758):
        window = np.array([(x, 720), (x + 64, 718), (x + 66, 790), (x, 792)])
        fill_paper(c, window)
        c.scribble(window, sky, 45, 10, 12, 0.6)
        c.stroke(window, dark, 9, 0.9, closed=True)
        c.stroke([(x + 32, 720), (x + 33, 792)], dark, 7, 0.9)
        c.stroke([(x, 755), (x + 66, 754)], dark, 7, 0.9)
    trunk = np.array([(150, 1180), (178, 820), (252, 820), (285, 1180)])      # tree
    fill_paper(c, trunk)
    c.scribble(trunk, brown, 86, 11, 14, 0.8)
    c.stroke(trunk, (90, 52, 30), 11, 0.9, closed=True)
    crown = curve([(215, 455), (330, 490), (382, 590), (372, 720), (290, 830), (170, 838), (62, 770), (30, 640), (66, 520), (130, 466)], True)
    fill_paper(c, crown)
    c.scribble(crown, green, 35, 11, 15, 0.7)
    c.scribble(crown, leaf, 120, 24, 13, 0.6)
    c.stroke(crown, leaf, 13, 0.9, closed=True)
    for x, y in ((140, 590), (255, 560), (300, 680), (190, 720), (105, 690)):
        c.scribble(circle(x, y, 22), red, 30, 7, 13, 0.95, 3)
    for x, y, colour in ((90, 1330, pink), (330, 1290, orange), (560, 1360, violet), (820, 1300, pink), (1050, 1350, yellow), (985, 1190, red)):
        c.stroke(curve([(x, y + 8), (x + 8, y + 70), (x - 2, y + 140)]), leaf, 11, 0.95)      # flowers
        for a in np.arange(0, 360, 72):
            d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * 30
            c.scribble(circle(x + d[0], y + d[1], 17), colour, 45 + a, 7, 12, 1.0, 3)
        c.scribble(circle(x, y, 14), yellow if colour != yellow else orange, 0, 6, 12, 1.0, 2)
    return c.sheet


def fill_paper(crayon, points):
    """Clean paper under a shape, as if nothing had been coloured there."""
    height, width = crayon.sheet.shape[:2]
    mask = fill(np.zeros((height, width), np.uint8), points)[..., None] / 255.0
    crayon.sheet = crayon.sheet * (1 - mask) + paper(crayon.random, height, width, (250, 248, 242), 4) * mask


# --------------------------------------------------------- flat, clean shapes

class Flat:
    """Even colours with smooth edges, drawn four times larger."""

    def __init__(self, width, height, colour):
        self.big = np.empty((height * 4, width * 4, 3), np.uint8)
        self.big[:] = colour

    def shape(self, points, colour):
        cv2.fillPoly(self.big, [np.int32(np.round(np.float64(points) * 4))], colour)

    def line(self, points, colour, thick):
        cv2.polylines(self.big, [np.int32(np.round(np.float64(points) * 4))], False, colour, int(thick * 4))

    def finish(self):
        height, width = self.big.shape[:2]
        return cv2.resize(self.big, (width // 4, height // 4), interpolation=cv2.INTER_AREA).astype(np.float32)


def rounded(points, radius=46):
    """A route with straight parts and round bends."""
    p, out = np.float64(points), [np.float64(points[0])]
    for a, b, c in zip(p, p[1:], p[2:]):
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        t = np.linspace(0, 1, 14)[:, None]
        out.extend((1 - t) ** 2 * (b + u * radius) + 2 * t * (1 - t) * b + t ** 2 * (b + v * radius))
    return np.array(out + [p[-1]])


def line_map():
    """A city map: a river, parks and five coloured lines with stations."""
    m = Flat(1600, 1600, (247, 245, 240))
    river = curve([(-60, 1180), (260, 1090), (520, 1180), (820, 1090), (1050, 840), (1320, 800), (1680, 560)])
    m.line(river, (174, 214, 232), 104)
    m.shape(curve([(180, 330), (330, 260), (470, 330), (450, 470), (300, 520), (170, 450)], True), (196, 222, 170))
    m.shape(curve([(1150, 1180), (1320, 1120), (1460, 1220), (1400, 1380), (1220, 1390), (1120, 1290)], True), (196, 222, 170))
    routes = [
        ((226, 60, 52), [(800, 1600), (800, 1240), (800, 700), (560, 460), (560, 0)]),
        ((32, 104, 190), [(0, 760), (420, 760), (800, 760), (1180, 760), (1420, 1000), (1420, 1600)]),
        ((246, 184, 36), [(0, 1380), (360, 1380), (800, 940), (1240, 500), (1240, 0)]),
        ((52, 152, 84), [(220, 0), (220, 620), (500, 900), (1000, 900), (1600, 900)]),
        ((130, 82, 168), [(1600, 240), (980, 240), (560, 240), (0, 240)]),
    ]
    for colour, points in routes:
        m.line(rounded(points), colour, 24)
    for x, y in ((560, 240), (800, 760), (800, 900), (800, 1240), (1240, 240), (220, 240), (1420, 1200), (360, 1380), (800, 1420), (1100, 640)):
        m.shape(circle(x, y, 40), (38, 38, 44))
        m.shape(circle(x, y, 27), (247, 245, 240))
    return m.finish()


def flat_poster():
    """A boat under a large sun, in the manner of old travel posters."""
    p = Flat(1200, 1600, (246, 232, 204))
    p.shape(circle(640, 560, 330, 120), (226, 82, 52))
    p.shape(circle(640, 560, 205, 100), (246, 176, 58))
    for x, y, s in ((300, 250, 1.0), (420, 330, 0.7), (980, 220, 0.85)):
        wing = np.array([(-70, -14), (-34, -34), (0, 0), (34, -34), (70, -14), (34, -20), (0, 18), (-34, -20)]) * s
        p.shape(curve(wing + (x, y), True), (34, 46, 78))
    p.shape(np.vstack([curve([(-40, 900), (160, 800), (330, 700), (480, 790), (640, 900)]), [(640, 1190), (-40, 1190)]]), (138, 186, 156))
    p.shape(np.vstack([curve([(620, 930), (820, 800), (1000, 680), (1130, 760), (1240, 830)]), [(1240, 1190), (620, 1190)]]), (52, 110, 118))
    p.shape([(560, 640), (560, 1010), (330, 1010)], (250, 244, 230))
    p.shape([(584, 690), (584, 1010), (770, 1010)], (246, 176, 58))
    p.shape([(560, 610), (582, 610), (582, 1040), (560, 1040)], (34, 46, 78))
    p.shape(np.vstack([[(300, 1034), (820, 1034)], curve([(820, 1034), (740, 1130), (560, 1150), (380, 1130), (300, 1034)])]), (170, 48, 44))
    for y, step, colour, shift in ((1110, 200, (92, 150, 140), 0), (1230, 240, (52, 110, 118), 90), (1370, 300, (34, 46, 78), 30)):
        top = []
        for x in np.arange(-step * 2 + shift, 1200 + step * 2, step):         # scallop waves
            a = np.linspace(np.pi, 0, 24)
            top.extend(np.stack([x + step / 2 + step / 2 * np.cos(a), y - 62 * np.sin(a) * step / 240 + 30], axis=1))
        p.shape(np.vstack([top, [(1200 + step * 2, 1640), (-step * 2, 1640)]]), colour)
    return p.finish()


# ---------------------------------------------------------------- watercolour

def watercolour_hills():
    """Misty hills, a pale sun and two pines, painted in wet layers."""
    width, height = 1600, 1000
    random = np.random.default_rng(12)
    sheet = paper(random, height, width, (250, 248, 243), 7)

    def wash(shape, colour, strength=0.8, soft=2.0, ragged=5.0, fade=None):
        """One layer of paint: darker rim, uneven pigment, slightly torn edge."""
        nonlocal sheet
        y, x = np.mgrid[0:height, 0:width].astype(np.float32)
        dx = (noise(random, height, width, 26) - 0.5) * ragged * 2
        dy = (noise(random, height, width, 26) - 0.5) * ragged * 2
        mask = cv2.remap(shape, x + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255
        mask = cv2.GaussianBlur(mask, (0, 0), soft)
        rim = np.clip(mask - cv2.GaussianBlur(mask, (0, 0), 11), 0, 1)
        pigment = 0.7 + 0.42 * noise(random, height, width, 90) + 0.16 * (noise(random, height, width, 3) - 0.5)
        density = mask * strength * pigment + rim * 0.38 * strength
        if fade is not None:
            density = density * fade
        sheet = sheet * (1 - np.clip(density, 0, 1)[..., None] * (1 - np.float32(colour) / 255))

    def hill(points):
        line = curve(points)
        return fill(np.zeros((height, width), np.uint8), np.vstack([line, [(width + 80, height + 40), (-80, height + 40)]]))

    rows = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    everything = np.full((height, width), 255, np.uint8)
    wash(everything, (120, 168, 214), 0.75, fade=np.clip(1 - rows * 1.9, 0, 1))
    wash(everything, (250, 190, 150), 0.8, fade=np.clip(1 - np.abs(rows - 0.48) * 3.4, 0, 1))
    wash(fill(np.zeros((height, width), np.uint8), circle(1010, 300, 78)), (244, 120, 84), 0.9, 2.0, 3)
    wash(hill([(-80, 560), (180, 430), (420, 500), (640, 390), (860, 480), (1120, 400), (1360, 490), (1680, 420)]), (150, 168, 206), 0.75)
    wash(hill([(-80, 600), (200, 590), (460, 640), (760, 540), (1020, 620), (1300, 540), (1680, 620)]), (104, 136, 170), 0.85)
    wash(hill([(-80, 700), (260, 740), (560, 690), (860, 760), (1180, 690), (1440, 740), (1680, 690)]), (74, 122, 122), 0.9)
    wash(hill([(-80, 800), (240, 850), (620, 900), (980, 860), (1320, 890), (1680, 830)]), (62, 96, 74), 0.95)
    for x, base, tall in ((210, 960, 700), (1400, 985, 820)):
        tree = np.zeros((height, width), np.uint8)
        fill(tree, [(x - 9, base), (x - 3, base - tall), (x + 3, base - tall), (x + 11, base)])
        for k in np.linspace(0.05, 0.86, 13):
            y, half = base - tall * (1 - k), 16 + 150 * k
            tip = random.uniform(0.85, 1.12, 2)
            fill(tree, [(x, y - 34), (x + half * tip[0], y + 40 + 24 * k), (x + half * 0.4, y + 30), (x, y + 40),
                        (x - half * 0.4, y + 30), (x - half * tip[1], y + 40 + 24 * k)])
        wash(tree, (40, 74, 66), 1.05, 1.6, 4)
    return sheet


# ------------------------------------------------------ a diagram on a desk

def diagram():
    """How rain works: four cards in a ring, a sun in the middle, felt-tip pens."""
    width, height, z = 1600, 1000, 2
    sheet = np.full((height * z, width * z, 3), (250, 249, 245), np.uint8)
    ink = (38, 40, 58)

    def area(points, colour, line=0):
        shape = [np.int32(np.round(np.float64(points) * z * 16))]
        if colour is not None:
            cv2.fillPoly(sheet, shape, colour, cv2.LINE_AA, 4)
        if line:
            cv2.polylines(sheet, shape, True, ink, line * z, cv2.LINE_AA, 4)

    def stroke(points, colour, thick):
        cv2.polylines(sheet, [np.int32(np.round(np.float64(points) * z * 16))], False, colour, thick * z, cv2.LINE_AA, 4)

    def card(x, y, colour, word):
        w, h, r = 200, 145, 34
        corners = [(x - w, y - h, 180), (x + w, y - h, 270), (x + w, y + h, 0), (x - w, y + h, 90)]
        outline = [(cx + (r if cx < x else -r) + r * np.cos(np.radians(a)), cy + (r if cy < y else -r) + r * np.sin(np.radians(a)))
                   for cx, cy, start in corners for a in range(start, start + 91, 15)]
        area(outline, colour, 9)
        size = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 2.1 * z, 10 * z)[0]
        cv2.putText(sheet, word, (int(x * z - size[0] / 2), int((y + 116) * z)), cv2.FONT_HERSHEY_SIMPLEX, 2.1 * z, ink, 10 * z, cv2.LINE_AA)

    def cloud(x, y, s, colour):
        for dx, dy, r in ((-62, 12, 40), (-18, -18, 52), (42, -8, 46), (78, 18, 32)):
            area(circle(x + dx * s, y + dy * s, r * s), colour)
        area([(x - 64 * s, y + 12 * s), (x + 80 * s, y + 12 * s), (x + 80 * s, y + 50 * s), (x - 64 * s, y + 52 * s)], colour)

    def arrow(points, colour=(228, 82, 60)):
        line = curve(points)
        way = line[-1] - line[-6]
        way = way / np.linalg.norm(way)
        side, tip = np.array([-way[1], way[0]]), line[-1] + way * 34
        stroke(line, colour, 20)
        area([tip, line[-1] - way * 8 + side * 36, line[-1] - way * 8 - side * 36], colour)

    card(290, 760, (164, 212, 240), "SEA")
    for k, y in enumerate((700, 745, 790)):
        x = np.linspace(145, 435, 60)
        stroke(np.column_stack([x, y + 13 * np.sin(x / 23 + k)]), (30, 104, 190), 12)
    card(290, 240, (214, 226, 240), "CLOUD")
    cloud(286, 215, 1.0, (255, 255, 255))
    card(1310, 240, (190, 196, 226), "RAIN")
    cloud(1306, 175, 0.8, (120, 130, 168))
    for x, y in ((1225, 236), (1275, 250), (1325, 236), (1375, 250)):
        stroke([(x, y), (x - 12, y + 36)], (30, 104, 190), 12)
    card(1310, 760, (186, 220, 160), "RIVER")
    area([(1170, 800), (1255, 660), (1330, 770), (1370, 715), (1440, 800)], (112, 124, 136))
    stroke(curve([(1262, 700), (1290, 745), (1262, 780), (1330, 806)]), (30, 104, 190), 18)
    for k in range(12):
        a = 2 * np.pi * k / 12
        stroke([(800 + 128 * np.cos(a), 500 + 128 * np.sin(a)), (800 + 178 * np.cos(a), 500 + 178 * np.sin(a))], (248, 176, 40), 16)
    area(circle(800, 500, 100), (252, 200, 50), 9)
    arrow([(230, 585), (212, 500), (228, 430)])
    arrow([(520, 200), (800, 130), (1062, 196)])
    arrow([(1372, 415), (1390, 500), (1374, 570)])
    arrow([(1080, 800), (800, 872), (538, 806)])
    return cv2.resize(sheet, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)


def phone_view(points, focus=1500.0, away=1720.0, lean=(27, -7, -3.5)):
    """Points of a flat sheet as a real camera sees them, held at an angle."""
    x, y, z = np.radians(lean)
    turn = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]]) @ \
        np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ \
        np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    seen = np.column_stack([points, np.zeros(len(points))]) @ turn.T
    return seen[:, :2] / (seen[:, 2:] + away) * focus


def diagram_photo():
    """The same diagram as somebody took it with a phone: askew, dim on one side."""
    random = np.random.default_rng(12)
    height, width = 1350, 1800
    grain = noise(random, height, width, 260)
    rings = 0.5 + 0.5 * np.sin((np.mgrid[0:height, 0:width][0] / 17.0 + grain * 9))
    desk = np.float32((112, 78, 54)) + (rings[..., None] - 0.5) * 26 + (noise(random, height, width, 5)[..., None] - 0.5) * 12
    page = np.float32([(0, 0), (1600, 0), (1600, 1000), (0, 1000)])
    corners = np.float32(phone_view(page - (800, 500)) + (width / 2, height / 2))
    turn = cv2.getPerspectiveTransform(page, corners)
    sheet = cv2.warpPerspective(diagram(), turn, (width, height), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones((1000, 1600), np.float32), turn, (width, height))
    shadow = cv2.GaussianBlur(cv2.warpAffine(mask, np.float32([[1, 0, 14], [0, 1, 20]]), (width, height)), (0, 0), 14)
    photo = desk * (1 - 0.5 * shadow[..., None])
    photo = photo * (1 - mask[..., None]) + sheet * mask[..., None]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    light = 1.02 - 0.34 * np.hypot((x - 420) / width, (y - 300) / height) ** 1.4
    photo = photo * light[..., None] * np.float32((1.0, 0.975, 0.92))
    photo = cv2.GaussianBlur(photo, (0, 0), 0.8) + random.normal(0, 2.4, photo.shape).astype(np.float32)
    coded = cv2.imencode(".jpg", np.clip(photo, 0, 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
    return cv2.imdecode(coded, cv2.IMREAD_COLOR)[..., ::-1]


DRAWINGS = {
    "diagram": diagram_photo,
    "ink": ink_town,
    "crayon": crayon_home,
    "map": line_map,
    "poster": flat_poster,
    "watercolour": watercolour_hills,
}


def make(folder, names=None):
    """Write the drawings and their plans. Returns {name: path of the picture}."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in names or DRAWINGS:
        picture = np.clip(DRAWINGS[name](), 0, 255).astype(np.uint8)
        paths[name] = folder / (f"{name}-photo.png" if name == "diagram" else f"{name}.png")
        cv2.imwrite(str(paths[name]), picture[..., ::-1])
        plan = pathlib.Path(__file__).with_name(f"{name}.json")
        if plan.exists() and not (folder / plan.name).exists():
            shutil.copy(plan, folder / plan.name)
    return paths


if __name__ == "__main__":
    for path in make(sys.argv[1] if len(sys.argv) > 1 else "drawings", sys.argv[2:]).values():
        print(path)
