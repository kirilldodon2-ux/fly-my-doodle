"""Tests of the skill: python3 -m unittest discover tests

They draw their own pictures, need no network and leave no files behind.
"""
import contextlib
import copy
import io
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKILL = next(p for p in (ROOT / "skill/fly-my-doodle", ROOT / "skills/fly-my-doodle") if p.exists())
sys.path[:0] = [str(SKILL / "scripts"), str(SKILL / "examples")]

import check
import drawing
import drawings
import flatten
import look
import rhythm
from drawing import Drawing, PlanError, load_image
from render import Painter

EXAMPLES = ("poster", "map", "ink", "crayon", "watercolour", "diagram")


class Flights(unittest.TestCase):
    """Every example drawing with its plan."""

    @classmethod
    def setUpClass(cls):
        cls.folder = pathlib.Path(tempfile.mkdtemp(prefix="flight-"))
        drawings.make(cls.folder)
        photo = load_image(cls.folder / "diagram-photo.png")
        cls.corners = flatten.find_corners(photo)
        cls.sheet = flatten.even_light(flatten.flatten(photo, cls.corners))
        cv2.imwrite(str(cls.folder / "diagram.png"), cls.sheet[..., ::-1])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def plan(self, name):
        return json.loads((self.folder / f"{name}.json").read_text("utf-8"))

    def test_first_frame_is_the_drawing(self):
        for name in EXAMPLES:
            with self.subTest(name):
                plan = self.plan(name)
                frame = Painter(plan, self.folder, 0.5).frame(0, 12, 24)
                same = check.drawing_match(plan, self.folder, frame[..., ::-1])
                self.assertGreater(same, 0.96)

    def test_loops_close(self):
        for name in EXAMPLES:
            plan = self.plan(name)
            if not plan.get("loop", True):
                continue
            with self.subTest(name):
                painter = Painter(plan, self.folder, 0.25)
                first, last = painter.frame(0, 8, 16), painter.frame(round(plan["seconds"] * painter.fps), 8, 16)
                self.assertLess(check.difference(first, last), 1.5)

    def test_plans_have_nothing_to_fix(self):
        for name in EXAMPLES:
            with self.subTest(name):
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    problems = look.show_plan(self.folder / f"{name}.json", self.folder / "sheet.png")
                self.assertFalse(problems, said.getvalue()[-600:])

    def test_a_film_passes_its_own_check(self):
        """The whole way once, short and small: render, then check the file."""
        film = self.folder / "poster.mp4"
        subprocess.run([sys.executable, str(SKILL / "scripts/render.py"), str(self.folder / "poster.json"), str(film), "--preview"],
                       check=True, capture_output=True)
        answer = subprocess.run([sys.executable, str(SKILL / "scripts/check.py"), str(self.folder / "poster.json"), str(film)],
                                capture_output=True, text=True)
        for name in ("file", "frozen frames", "black or empty frames", "loop seam", "peak speed", "contrast"):
            self.assertIn(f"ok   {name}", answer.stdout)

    def test_small_colours_survive(self):
        """A poster with twenty colours, the last ones only in a few small spots."""
        picture = np.full((600, 600, 3), (90, 40, 30), np.uint8)
        colours = [(20 + 60 * (i % 4), 40 + 50 * (i // 4), 250 - 45 * (i % 5)) for i in range(19)]
        for i, colour in enumerate(colours):
            size = 90 if i < 14 else 12
            y, x = 10 + 118 * (i // 5), 10 + 118 * (i % 5)
            picture[y:y + size, x:x + size] = colour
        palette = drawing.find_palette(picture)
        self.assertEqual(len(palette), 20)
        shown = palette[drawing.colour_map(picture, palette)]
        self.assertTrue((shown == picture).all())

    def test_lost_frames_are_noticed(self):
        painter = Painter(self.plan("crayon"), self.folder, 0.25)
        film = [painter.frame(80 + i, 4, 8).copy() for i in range(8)]
        whole = max(check.unevenness(*film[i:i + 3]) for i in range(6))
        torn = film[:3] + film[5:]
        self.assertLess(whole, 0.3)
        self.assertGreater(max(check.unevenness(*torn[i:i + 3]) for i in range(4)), 0.6)

    def test_photo_becomes_a_straight_sheet(self):
        height, width = self.sheet.shape[:2]
        self.assertAlmostEqual(width / height, 1.6, delta=0.03)
        original = cv2.resize(np.clip(drawings.diagram(), 0, 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_AREA)
        away = np.abs(original.astype(int) - self.sheet).max(axis=2)
        self.assertLess(np.median(away), 8)
        paper = self.sheet[5:40, ::20].reshape(-1, 3)  # as light on the left as on the right
        self.assertLess(np.ptp(paper.mean(axis=1)), 14)

    def test_things_on_a_coloured_card_are_cut_out_cleanly(self):
        sheet = Drawing(self.folder / "diagram.png", "paper")
        wave = {"name": "wave", "lasso": [[120, 677], [452, 677], [452, 722], [120, 722]]}
        area = sheet.select(wave).sum() / sheet.zoom ** 2
        self.assertEqual(wave["cut"], "wrap")
        self.assertLess(area, 0.55 * 332 * 45)

    def test_mistakes_in_a_plan_are_explained(self):
        good = self.plan("poster")

        def broken(change):
            plan = copy.deepcopy(good)
            change(plan)
            with self.assertRaises((PlanError, SystemExit)) as caught:
                Painter(plan, self.folder, 0.1)
            return str(caught.exception)

        self.assertIn("dept", broken(lambda p: p["layers"][3].update(dept=1)))
        self.assertIn("dance", broken(lambda p: p["layers"][3].update(act=[{"do": "dance", "t": 1}])))
        self.assertIn("loop", broken(lambda p: p["layers"][-1].pop("break")))
        self.assertIn("nobody", broken(lambda p: p["layers"][4].update({"with": "nobody"})))
        self.assertIn("goes with", broken(lambda p: p["layers"][3].update({"with": "mast"})))

    def test_hidden_parts_take_no_foreign_colour(self):
        """Under a station a red line stays red, whatever crosses it there."""
        scene = Painter(self.plan("map"), self.folder, 0.1).scene
        for name in ("red line", "blue line", "green line"):
            line = next(b for b in scene.bodies if b.name == name)
            self.assertEqual([len(c.front) for c in line.slab.children], [], name)

    def test_a_part_rides_on_its_owner(self):
        scene = Painter(self.plan("poster"), self.folder, 0.1).scene
        hull, mast = (next(b for b in scene.bodies if b.name == name) for name in ("hull", "mast"))
        apart = [np.linalg.norm(hull.pose(t)[1] - mast.pose(t)[1]) for t in (0.0, 1.5, 1.8, 2.1)]
        self.assertGreater(np.linalg.norm(hull.pose(1.7)[1] - hull.pose(0)[1]), 0.1)
        self.assertLess(np.ptp(apart), 1e-9)


class Pieces(unittest.TestCase):
    """Things that were wrong once and must not come back."""

    def test_walls_face_outwards(self):
        from solids import Slab, View
        square = np.float64([[40, 40], [60, 40], [60, 60], [40, 60]])
        slab = Slab([(square, False)], np.array([200.0] * 3), np.array([100.0] * 3), 1.0, 0.2, View([50, 50], 100))
        away = (slab.front[slab.walls].mean(axis=1) - slab.front.mean(axis=0))[:, :2]
        outwards = (slab.wall_normals(slab.deep)[:, :2] * away).sum(axis=1)
        self.assertTrue((outwards > 0).all())

    def test_timid_motion_is_refused(self):
        times = np.arange(180) / 30
        even = np.full(180, 0.6)
        self.assertFalse(all(good for _, good, _ in rhythm.judge(times, even, even * 0.6, [], "lively")))
        alive = 0.15 + 3.0 * np.exp(-((times[:, None] - [1.0, 3.0, 5.0]) / 0.3) ** 2).max(axis=1)
        self.assertTrue(all(good for _, good, _ in rhythm.judge(times, alive, alive * 0.5, [(2.0, "hop"), (4.0, "drop")], "lively")))


class Package(unittest.TestCase):
    """What people download: text they can read, nothing hidden."""

    def test_only_readable_text(self):
        for path in SKILL.rglob("*"):
            if path.is_dir() or "__pycache__" in path.parts:
                continue
            with self.subTest(path.name):
                self.assertIn(path.suffix or path.name, (".md", ".py", ".json", ".yaml", ".svg", "LICENSE"))
                text = path.read_text("utf-8")
                self.assertIsNone(re.search(r"[A-Za-z0-9+/]{200,}", text), "looks like a blob")
                if path.suffix == ".py":
                    self.assertLess(max(map(len, text.splitlines())), 180, "looks minified")

    def test_front_matter(self):
        text = (SKILL / "SKILL.md").read_text("utf-8")
        head = text.split("---")[1]
        self.assertIn("name: fly-my-doodle", head)
        description = re.search(r"^description: (.+)$", head, re.M).group(1)
        self.assertLess(len(description), 1024)

    def test_links_lead_somewhere(self):
        for path in SKILL.rglob("*.md"):
            for link in re.findall(r"\]\(([^)#]+)\)", path.read_text("utf-8")):
                if "://" not in link:
                    self.assertTrue((path.parent / link).exists(), f"{path.name}: {link}")

    def test_scripts_do_not_go_online(self):
        for path in SKILL.rglob("*.py"):
            self.assertIsNone(re.search(r"urllib|requests|socket|http", path.read_text("utf-8")), path.name)


if __name__ == "__main__":
    unittest.main()
