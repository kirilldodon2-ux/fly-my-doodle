"""See what the scripts see, before anything is rendered.

    python3 look.py drawing.png sheet.png    a grid with coordinates, the colours
    python3 look.py plan.json sheet.png      the layers, the flight, its rhythm

The second one also prints what is wrong with the plan: things the camera
hits, a doorway it misses, moves nobody will notice, stretches where nothing
happens. Exit code 1 means there is something to fix.
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

import rhythm
from drawing import MOST_COLOURS, colour_map, evenness, find_palette, is_clean, load_image, paper_colour, to_lab
from rhythm import label
from solids import Piece

INKS = [(40, 40, 220), (200, 90, 20), (30, 150, 40), (190, 40, 170), (20, 140, 230), (150, 130, 0), (90, 60, 160), (60, 60, 60)]


# ------------------------------------------------------------------ the drawing

def show_drawing(path, output):
    image = load_image(path)
    height, width = image.shape[:2]
    scale = 1500 / max(height, width)
    sheet = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    step = next(s for s in (10, 20, 25, 50, 100, 200, 250, 500, 1000) if max(height, width) / s <= 16)
    for value in range(0, max(height, width), step):
        at = int(value * scale)
        for line, inside in ((((at, 0), (at, sheet.shape[0])), value < width), (((0, at), (sheet.shape[1], at)), value < height)):
            if inside:
                cv2.line(sheet, *line, (255, 255, 255), 2)
                cv2.line(sheet, *line, (0, 0, 0), 1)
        if value < width:
            label(sheet, str(value), (at + 3, 13), 0.45)
        if value < height:
            label(sheet, str(value), (3, at + 13), 0.45)
    print(f"{path}: {width} x {height} pixels")
    palette = find_palette(image)
    share = (np.abs(image[:, :, None].astype(int) - palette[None, None, :16]).max(axis=3).min(axis=2) < 14).mean()
    even = evenness(image)[0]
    fits = f"{share:.0%} of it fits {min(len(palette), 16)} colours, {even:.0%} has no grain at all"
    style = "flat" if share > 0.88 and even > 0.3 else "paper"
    if style == "paper" or is_clean(image):
        print(f"suggested style: {style} ({fits})")
    else:
        print(f"suggested style: look at it yourself ({fits}). Evenly filled shapes: flat. Visible strokes, gaps or grain: paper")
    if style == "flat":
        if len(palette) == MOST_COLOURS:
            print(f"more than {MOST_COLOURS} colours: in the flat style the rarest ones would be lost, so take paper")
        labels = colour_map(image, palette)
        print("colours, with a point to pick inside each of the largest areas [x, y] (share of the picture):")
        for index, colour in enumerate(palette):
            found = []
            _, zones, stats, _ = cv2.connectedComponentsWithStats((labels == index).astype(np.uint8), connectivity=4)
            for i in sorted(range(1, len(stats)), key=lambda i: -stats[i, 4])[:8]:
                if stats[i, 4] < 30:
                    break
                deep = cv2.distanceTransform(np.pad((zones == i).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                y, x = np.unravel_index(deep.argmax(), deep.shape)
                found.append(f"[{x}, {y}] {stats[i, 4] / labels.size:.1%}")
                at = (int(x * scale), int(y * scale))
                cv2.circle(sheet, at, 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(sheet, at, 3, (0, 0, 0), -1, cv2.LINE_AA)
            print(f"  {tuple(int(v) for v in colour)}: {', '.join(found)}")
    else:
        paper = paper_colour(image)
        away = np.linalg.norm(to_lab(image) - to_lab(np.uint8([[paper]])), axis=2)
        print(f"paper colour {tuple(int(v) for v in paper)}, {(away < 9).mean():.0%} of the sheet is empty")
    cv2.imwrite(str(output), sheet[..., ::-1])
    print(f"grid: {output}")


# ---------------------------------------------------------------------- the plan

def show_plan(path, output):
    from render import NEAR, Painter
    plan = json.loads(path.read_text("utf-8"))
    plan["frame"]["fps"] = 60
    painter = Painter(plan, path.resolve().parent, 270 / plan["frame"]["size"][0])
    painter.jitter = (0, 0)
    scene, camera = painter.scene, painter.camera
    solid = [b for b in scene.bodies if not b.far and not isinstance(b, Piece)]
    problems = []
    passes = [p for body in solid for p in passing(body, scene, camera)]
    through = min((p[0] for p in passes if p[3]), default=scene.length)
    passes = [p for p in passes if p[0] <= through]  # behind the doorway the next copy begins
    print("time   what the camera meets")
    closest = {}
    for item in passes:  # of the many peaks of one ridge only the nearest matters
        name = (base_name(item[1]), item[3], item[2] >= 0)
        if name not in closest or item[2] > closest[name][2]:
            closest[name] = item
    for time, body, clearance, door in sorted(closest.values(), key=lambda p: p[0]):
        if door:
            good = clearance > 0.004 and time > scene.doorway["opens"] + 0.2
            note = f"flies through the doorway, {clearance:.3f} from its edge" if good else \
                "MISSES THE DOORWAY" if clearance <= 0.004 else f"ARRIVES BEFORE IT OPENS at {scene.doorway['opens']:.2f}"
        else:
            good = clearance < 0
            note = f"passes at {-clearance:.2f}" + (" (close)" if clearance > -0.25 else "") if good else "FLIES RIGHT INTO IT"
        if clearance > -1.5 or not good:
            print(f"{time:5.2f}  {body.name}: {note}")
        if not good:
            problems.append(f"{time:.2f} s, {body.name}: {note.lower()}")
    if scene.doorway and camera.loop and not any(p[3] for p in passes):
        problems.append(f"the camera never reaches the doorway '{scene.doorway['name']}': the last point has to be deeper than it")
    for body in scene.bodies:
        if isinstance(body, Piece) and scene.hits_lens(body, 0.0) is not None:
            problems.append(f"{scene.hits_lens(body, 0.0):.2f} s, {body.name}: the camera flies through it, "
                            "open the way earlier or bring the camera there later")
    times, fast, middle = rhythm.measure((painter.frame(k * 2, 2, 2) for k in range(int(scene.length * 30) + 1)), 30)
    print("\ntime   what happens")
    for time, name in sorted(scene.events):
        if not 0 <= time < scene.length and not (camera.loop and -scene.length < time < 0):
            problems.append(f"{time:.2f} s, {name}: outside the film")
            continue
        size, seen = effect(painter, name.split(":")[0], time)
        text = ("moves more than 5 frame widths" if size > 5 else f"moves {size:.2f} of the frame width") if seen else \
            f"OUT OF SIGHT, {whereabouts(painter, name.split(':')[0], time)}"
        print(f"{time:5.2f}  {name}, {text}")
        if not seen or size < 0.05:
            problems.append(f"{time:.2f} s, {name}: "
                            + (f"nobody sees it, it is {whereabouts(painter, name.split(':')[0], time)}" if not seen else "too small to notice"))
    if camera.loop:
        for body in scene.bodies:  # what began before the loop point has to be over by then
            turn, position = body.pose(0.0)
            if np.abs(turn - np.eye(3)).max() > 0.004 or np.abs(position - body.pivot).max() > 0.002 * body.order:
                problems.append(f"{body.name}: not back in its place at 0 s, start its move earlier or make it shorter")
    print("\nrhythm")
    events = [(time % scene.length, name) for time, name in scene.events]
    for name, good, text in rhythm.judge(times, fast, middle, events, plan.get("tempo", "lively")):
        print(f"{'ok  ' if good else 'FIX '} {name}: {text}")
        if not good:
            problems.append(f"{name}: {text}")
    for body in solid:
        if body.lying:
            under = [t for t in times if (camera.place_at(t) - body.pivot - body.slab.front[0]) @ body.slab.normal < 0.01]
            if under:
                problems.append(f"{under[0]:.2f} s, {body.name}: the camera dives under the floor")
    problems += bare_edges(painter, solid, NEAR)
    cv2.imwrite(str(output), plan_sheet(painter, solid, times, fast, middle)[..., ::-1])
    print(f"\nsheet: {output}")
    print("The plan is ready to render." if not problems else "To fix:\n- " + "\n- ".join(problems))
    return bool(problems)


def base_name(body):
    """'hills 3' -> 'hills'."""
    start, _, end = body.name.rpartition(" ")
    return start if end.isdigit() and start else body.name


def passing(body, scene, camera):
    """Moments when the camera crosses the plane of a thing, and how close."""
    door = scene.doorway is not None and body is scene.doorway["body"]
    if body.lying or scene.doorway is not None and body.name == scene.doorway["name"]:
        return []
    times = np.arange(0, scene.length + 1e-6, 1 / 120)
    local = []
    for t in times:
        turn, position = body.pose(t)
        local.append((camera.place_at(t) - position) @ turn)
    local = np.array(local)
    level = np.median(body.slab.front[:, 2])
    side = local[:, 2] - level
    result = []
    for i in np.flatnonzero((side[:-1] < 0) & (side[1:] >= 0)):
        if not door and not body.since <= times[i] < body.until:
            continue
        spot = local[i] + (local[i + 1] - local[i]) * -side[i] / (side[i + 1] - side[i])
        shape = scene.doorway["contour"] if door else body.slab.front[:body.slab.sizes[0]]
        away = cv2.pointPolygonTest(np.float32(shape[:, :2]), (float(spot[0]), float(spot[1])), True)
        if away > 0 and not door and len(body.slab.sizes) > 1:  # maybe through a hole of the shape
            sizes = np.cumsum(body.slab.sizes)
            holes = [cv2.pointPolygonTest(np.float32(body.slab.front[a:b, :2]), (float(spot[0]), float(spot[1])), True)
                     for a, b in zip(sizes, sizes[1:])]
            away = -max(holes) if max(holes) > 0 else away
        result.append((times[i], body, away / body.order, door))
    return result


def effect(painter, name, time):
    """How far an action moves its thing on the screen, camera left aside."""
    best, seen_ever = 0.0, False
    for after in np.arange(0.04, 0.84, 0.05):
        turn, place = painter.camera.pose(time + after)
        half = painter.size[1] / painter.size[0] / 2
        for body in painter.scene.bodies:
            if name not in (body.name, body.name.split(" (")[0]) or not body.since <= time + after < body.until:
                continue
            looks = []
            for moment in (time - 0.45, time + after):
                body_turn, position = body.pose(moment)
                p = body.slab.front @ (turn @ body_turn).T + turn @ (position - place)
                looks.append((p[:, :2] / np.maximum(p[:, 2:], 0.03), p[:, 2] > 0.03))
            (a, a_front), (b, b_front) = looks
            near = a_front & (np.abs(a[:, 0]) < 0.5) & (np.abs(a[:, 1]) < half) | \
                b_front & (np.abs(b[:, 0]) < 0.5) & (np.abs(b[:, 1]) < half)
            if near.any():
                seen_ever = True
                best = max(best, float(np.percentile(np.linalg.norm(b - a, axis=1)[near], 80)))
    return best, seen_ever


def whereabouts(painter, name, time):
    """Where a thing is that the camera does not see at this moment."""
    turn, place = painter.camera.pose(time)
    for body in painter.scene.bodies:
        if name in (body.name, body.name.split(" (")[0]) and body.since <= time < body.until:
            x, y, z = turn @ (body.pose(time)[1] - place)
            if z < 0.03:
                return "behind the camera"
            x, y = x / z, y / z / (painter.size[1] / painter.size[0])  # the frame reaches from -0.5 to 0.5
            sides = [word for word, out in (("left of", x < -0.5), ("right of", x > 0.5), ("above", y < -0.5), ("below", y > 0.5)) if out]
            return " and ".join(sides) + " the frame" if sides else "hardly in the frame"
    return "not there at this time"


def bare_edges(painter, solid, near_plane):
    """Moments when the bottom or the cut-off end of a ridge can be seen."""
    found, half = {}, painter.size[1] / painter.size[0] / 2
    for time in np.arange(0, painter.length, 0.1):
        turn, place = painter.camera.pose(time)
        for body in solid:
            body_turn, position = body.pose(time)
            for a, b in body.limits:
                line = a + (b - a) * np.linspace(0, 1, 160)[:, None]
                p = line @ (turn @ body_turn).T + turn @ (position - place)
                p = p[p[:, 2] > near_plane]
                flat = p[:, :2] / p[:, 2:]
                flat = flat[(np.abs(flat[:, 0]) < 0.5) & (np.abs(flat[:, 1]) < half)]
                for other in solid:  # a nearer thing may cover it
                    if len(flat) == 0:
                        break
                    if other.order >= body.order:
                        continue
                    other_turn, where = other.pose(time)
                    q = other.slab.front[:other.slab.sizes[0]] @ (turn @ other_turn).T + turn @ (where - place)
                    from render import clip_near
                    q = clip_near(q)
                    if len(q) >= 3:
                        shape = np.float32(q[:, :2] / q[:, 2:])
                        flat = flat[[cv2.pointPolygonTest(shape, (float(x), float(y)), False) < 0 for x, y in flat]]
                if len(flat):
                    found.setdefault(body.name, time)
    return [f"{time:.1f} s, {name}: its lower or outer edge comes into sight, keep the camera higher or closer to the middle, or lower 'follow' so that it turns less"
            for name, time in found.items()]


def plan_sheet(painter, solid, times, fast, middle):
    """Left: layers on the drawing. Right: the flight from above and from the side."""
    scene, camera = painter.scene, painter.camera
    image, view = scene.drawing.image, camera.view
    scale = 900 / max(image.shape[:2])
    left = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    left = (left * 0.45 + 255 * 0.55).astype(np.uint8)
    names = []
    for body in solid:
        if base_name(body) not in names:
            names.append(base_name(body))
        body.tint = INKS[names.index(base_name(body)) % len(INKS)]
    named = set()
    for body in solid:
        points = body.slab.front + body.pivot
        flat = points[:, :2] / points[:, 2:] * view.width + view.centre
        start = 0
        for size in body.slab.sizes:
            cv2.polylines(left, [np.int32(flat[start:start + size] * scale * 16)], True, body.tint, 2, cv2.LINE_AA, 4)
            start += size
        inside = flat[(flat > 0).all(axis=1) & (flat < image.shape[1::-1]).all(axis=1)]
        if base_name(body) not in named and len(inside):
            named.add(base_name(body))
            spot = flat.mean(axis=0) if not body.limits else inside[inside[:, 1].argmin()] + [0, 26 / scale]
            x, y = np.clip(spot * scale, 12, [left.shape[1] - 110, left.shape[0] - 8]).astype(int)
            label(left, f"{base_name(body)} {body.order:.2f}", (int(x) - 10, int(y)), 0.45, body.tint)
    corner = view.centre - np.array([view.width, view.width * painter.size[1] / painter.size[0]]) / 2
    other = 2 * view.centre - corner
    cv2.rectangle(left, tuple(np.int32(corner * scale)), tuple(np.int32(other * scale)), (0, 0, 0), 1)
    side = 640
    path = np.array([camera.place_at(t) for t in times])
    deepest = max([b.order for b in solid] + [path[:, 2].max()]) * 1.08
    panels = []
    for axis, title in ((0, "from above"), (1, "from the side")):
        panel = np.full((side, left.shape[0] // 2, 3), 255, np.uint8)
        wide = panel.shape[1]

        def at(points):
            return np.column_stack([points[:, axis] / deepest * side + wide / 2, side - 14 - points[:, 2] / deepest * (side - 40)])

        for body in solid:
            points = at((body.slab.front[1:-3] if body.lying else body.slab.front) + body.pivot)
            low, high = points.min(axis=0), points.max(axis=0)
            cv2.line(panel, tuple(np.int32(np.clip([low[0], low[1]], -9999, 9999))), tuple(np.int32(np.clip([high[0], high[1]], -9999, 9999))), body.tint, 3)
            if (axis, base_name(body)) in named:
                continue
            named.add((axis, base_name(body)))
            label(panel, base_name(body), (int(np.clip(high[0] - 60, 2, wide - 90)), int(high[1]) - 4), 0.36, body.tint)
        line = at(path)
        cv2.polylines(panel, [np.int32(line)], False, (0, 0, 0), 2, cv2.LINE_AA)
        for second in range(int(scene.length) + 1):
            k = min(int(np.searchsorted(times, second)), len(line) - 1)
            cv2.circle(panel, tuple(np.int32(line[k])), 4, (0, 0, 0), -1, cv2.LINE_AA)
            label(panel, f"{second}s", (int(line[k][0]) + 6, int(line[k][1]) + 4), 0.4)
        label(panel, title, (8, 18), 0.5)
        panels.append(panel)
    right = np.hstack(panels)
    tall = max(left.shape[0], right.shape[0])
    left, right = (np.vstack([p, np.full((tall - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in (left, right))
    upper = np.hstack([left, right])
    lower = rhythm.strip(times, fast, middle, scene.events, upper.shape[1], seconds=scene.length)
    return np.vstack([upper, lower[..., ::-1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=pathlib.Path, help="a drawing or a plan")
    parser.add_argument("sheet", type=pathlib.Path, help="where to put the picture")
    options = parser.parse_args()
    if options.input.suffix == ".json":
        sys.exit(show_plan(options.input, options.sheet))
    show_drawing(options.input, options.sheet)


if __name__ == "__main__":
    main()
