"""Plan -> scene: every layer of the plan becomes a board in space."""
import copy

import cv2
import numpy as np

from drawing import Drawing, PlanError, shrink
from outlines import filled, go_on_behind, outlines, pieces, shatter, split_peaks
from moves import HINGES, MOVES, Dodge, Drop, Shard, Swing, Sway, Travel, Turn, make_move
from solids import Body, Floor, Piece, Slab

LAYER_KEYS = {
    "name", "type", "pick", "lasso", "line", "all", "holes", "cut", "slack", "gap", "ink", "depth",
    "thickness", "relief", "horizon", "beyond", "extend", "side", "turn", "sway", "dodge", "act", "travel", "meet", "follow", "with", "shadow", "break",
}


class Scene:
    """All bodies of one copy of the drawing, and the doorway to the next copy."""

    def __init__(self, plan, folder, camera):
        self.plan, self.camera, self.view = plan, camera, camera.view
        self.style = plan.get("style", "flat")
        if self.style not in ("flat", "paper"):
            raise PlanError("'style' has to be \"flat\" or \"paper\"")
        self.length = float(plan["seconds"])
        self.drawing = Drawing(folder / plan["image"], self.style, plan.get("paper"))
        self.random = np.random.default_rng(plan.get("seed", 4))
        self.shadow = float(plan.get("shadow", 0.0 if self.style == "flat" else 0.3))
        self.bodies, self.doorway, self.trips, self.events, self.homes = [], None, {}, [], {}
        self.riders = []  # parts that are carried by another thing
        self.strength = {}  # of the shadow, for layers with their own
        for layer in plan["layers"]:  # listed from the nearest to the farthest
            self.build(dict(layer))
        for body, owner in self.riders:
            body.owner = self.homes.get(owner)
            above = body
            while above is not None:  # nobody may be carried by itself
                above = above.owner
                if above is body:
                    body.owner = None
            if body.owner is None:
                raise PlanError(f"layer '{body.name}' goes with '{owner}', which is not a separate shape of this plan")
        if plan.get("loop", True) and self.doorway is None:
            raise PlanError("a loop needs one layer with 'break': the way into the next copy (or set \"loop\": false)")
        self.add_background(plan)
        self.bodies.sort(key=lambda body: -body.order)
        for body in self.bodies:
            body.shadow = self.shadow * self.strength.get(body.name.split(" (")[0].rstrip(" 0123456789"), 1.0)

    def build(self, layer):
        name = layer.get("name")
        if not name or "depth" not in layer:
            raise PlanError(f"layer {layer} needs a 'name' and a 'depth'")
        unknown = set(layer) - LAYER_KEYS
        if unknown:
            raise PlanError(f"layer '{name}': unknown {', '.join(sorted(unknown))}")
        if "shadow" in layer:
            self.strength[name.rstrip(" 0123456789")] = float(layer["shadow"])
        kind = layer.get("type", "shape")
        if kind == "ridge":
            self.build_paper_ridge(layer) if self.style == "paper" else self.build_flat_ridge(layer)
        elif kind == "shape":
            self.build_shape(layer)
        elif kind == "floor":
            self.build_floor(layer)
        else:
            raise PlanError(f"layer '{name}': type has to be \"shape\", \"ridge\" or \"floor\"")

    def add_background(self, plan):
        """Whatever is left of the drawing hangs far behind all layers."""
        d = self.drawing
        if self.style == "flat":
            self.sky = d.palette[d.colour_at(plan.get("sky", [2, 2]))]
            return
        texture = d.texture(~d.taken, mirror=False)
        z = float(plan.get("backdrop_depth", 1.6 * max(b.order for b in self.bodies)))
        size = 40.0 * d.width
        sheet = [(-size, -size), (size, -size), (size, size), (-size, size)]
        self.sky = np.median(texture.image.reshape(-1, 3)[::97], axis=0)
        slab = Slab([(np.float64(sheet), False)], self.sky, self.sky, z, 0, self.view, texture)
        backdrop = Body("backdrop", slab, [0, 0, z], z)
        backdrop.far = True
        self.bodies.append(backdrop)

    # -- layers that grow from the ground ------------------------------------------

    def build_flat_ridge(self, layer):
        """A mountain line, skyline, waves or treetops of even colour."""
        d = self.drawing
        near, far = np.broadcast_to(np.float64(layer["depth"]), 2)
        split = far > near  # a range of depths: every peak stands on its own
        if "pick" not in layer:
            raise PlanError(f"layer '{layer['name']}': in the flat style a ridge needs a 'pick'")
        wanted = np.isin(d.labels, [d.colour_at(p) for p in layer["pick"]])
        if "lasso" in layer:
            wanted &= d.area(layer["lasso"])
        wanted |= d.taken
        strip = 2 * d.zoom
        wanted[-strip:] = True
        parts = [p for p in pieces(wanted, 30 * d.zoom ** 2) if p[-1].any()]
        mask = filled(parts[0])
        own = mask & ~d.taken
        own[-strip:] = False
        base = d.colour_at(layer["pick"][0])
        floor = d.height + 1200.0 * d.height / 643
        chains = self.ground_chains(mask, own, floor)
        if split:
            peaks = [p for chain in chains for p in split_peaks(chain, floor)]
        else:
            peaks = [p for chain in chains for p in split_peaks(chain, floor, prominence=np.inf)]
            for peak in peaks:
                peak.leans = [0.0, 0.0]
        spots = []
        wide = np.pad(own & (d.labels != base), ((0, 0), (d.width * d.zoom,) * 2), mode="symmetric")
        labels = np.pad(d.labels, ((0, 0), (d.width * d.zoom,) * 2), mode="symmetric")
        for spot in pieces(wide, 25 * d.zoom ** 2):
            spot = filled(spot)
            points = (np.argwhere(spot)[::97, ::-1] + 0.5) / d.zoom - [d.width, 0]
            spots.append((spot, points.mean(axis=0), points.tolist()))
        tops = np.array([p.height for p in peaks])
        rank = (tops.max() - tops) / max(np.ptp(tops), 1e-6)  # taller peaks stand farther
        depths = near + (far - near) * rank
        if len(peaks) > 1:
            depths = depths + self.random.uniform(-0.01, 0.01, len(peaks))
        owners = [next((i for i, p in enumerate(peaks) if p.part[0, 0] <= middle[0] <= p.part[-1, 0]), 0)
                  for _, middle, _ in spots]
        if split:
            for i in np.argsort(depths):
                peaks[i].make_way([points for (_, _, points), owner in zip(spots, owners) if depths[owner] > depths[i]])
        thickness, relief = layer.get("thickness", 0.1), layer.get("relief", 0.02)
        colour, shade = d.palette[base], self.flat_shade(layer, base)
        slabs = [Slab([(p.polygon(), False)], colour, shade, z, thickness * z, self.view) for z, p in zip(depths, peaks)]
        for (spot, _, _), owner in zip(spots, owners):
            z = depths[owner]
            for detail in self.details(spot, labels, -1, z, relief * z, [d.width, 0]):
                slabs[owner].add(detail)
        for i, (z, slab) in enumerate(zip(depths, slabs)):
            motion = self.motion_of(layer, np.array([0, 0, z]))
            body = Body(f"{layer['name']} {i}" if len(slabs) > 1 else layer["name"], slab, [0, 0, z], z, motion)
            body.limits = self.limits_of(peaks[i].polygon(), floor, z, sides=not split)
            self.bodies.append(body)
        d.take(mask)

    def ground_chains(self, mask, own, floor):
        """The line of a ridge from left to right, continued as a mirror image.

        Where a nearer thing stands in front, the line goes on behind it.
        """
        d = self.drawing
        pad = ((0, 0), (d.width * d.zoom,) * 2)
        wide = np.pad(mask, pad, mode="symmetric")
        polygon = outlines(wide, d.zoom, d.unit)[0][0]
        mine, cover = np.pad(own, pad, mode="symmetric"), np.pad(d.taken, pad, mode="symmetric")
        far, near = (cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) for m in (mine, cover))
        spots = np.clip((polygon * d.zoom).astype(int), 0, [wide.shape[1] - 1, wide.shape[0] - 1])
        far_here, near_here = far[spots[:, 1], spots[:, 0]], near[spots[:, 1], spots[:, 0]]
        hidden = (far_here > 3.5 * d.unit * d.zoom) & (near_here < far_here)

        def out_of_sight(a, b):
            """Does a line keep behind nearer things all the way?"""
            line = a + (b - a) * np.linspace(0, 1, 200)[:, None] + [d.width, 0]
            line = (line[line[:, 1] < d.height - 1] * d.zoom).astype(int)
            line = np.clip(line, 0, [wide.shape[1] - 1, wide.shape[0] - 1])
            return bool((np.minimum(far, near)[line[:, 1], line[:, 0]] < 4 * d.unit * d.zoom).all())

        polygon = polygon - [d.width, 0]
        ground = np.flatnonzero(polygon[:, 1] > d.height - 4.0)
        chains = []
        for start, end in zip(ground, np.r_[ground[1:], ground[0] + len(polygon)]):
            if end - start > 1:  # everything between two points of the ground line
                index = np.arange(start, end + 1) % len(polygon)
                index = index if polygon[index[0], 0] < polygon[index[-1], 0] else index[::-1]
                unseen = hidden[index]
                unseen[[0, -1]] = unseen[[1, -2]]
                if not unseen.all():
                    chains.append(go_on_behind(polygon[index], unseen, floor, out_of_sight))
        return chains

    def build_paper_ridge(self, layer):
        """The same for textured pictures: everything below a drawn line."""
        d, name = self.drawing, layer["name"]
        if "line" not in layer:
            raise PlanError(f"layer '{name}': in the paper style a ridge needs a 'line' from left to right")
        z = float(np.mean(layer["depth"]))
        line = np.float64(layer["line"])
        if layer.get("cut") != "exact":
            line = d.snap_line(line, layer.get("slack", 0.03) * d.height)
        smooth = cv2.approxPolyDP(np.float32(line * 16)[:, None], 0.7 * d.unit * 16, False)[:, 0] / 16.0
        if len(smooth) < 2:
            raise PlanError(f"layer '{name}': the line is too short")
        spans = smooth[0, 0] <= 0.03 * d.width and smooth[-1, 0] >= 0.97 * d.width
        floor = 2.0 * d.height
        if spans:  # from edge to edge: continue as a mirror image on both sides
            smooth[0, 0], smooth[-1, 0] = 0, d.width
            left = smooth[::-1] * [-1, 1]
            right = smooth[::-1] * [-1, 1] + [2 * d.width, 0]
            smooth = np.vstack([left[:-1], smooth, right[1:]])
        polygon = np.vstack([smooth, [(smooth[-1, 0], floor), (smooth[0, 0], floor)]])
        mask = d.area(np.clip(polygon, [0, -10], [d.width, d.height + 10]))
        texture = d.texture(mask & ~d.taken)
        slab = self.paper_slab(layer, [(polygon, False)], texture, z, layer.get("thickness", 0.05) * z)
        body = Body(name, slab, [0, 0, z], z, self.motion_of(layer, np.array([0, 0, z])))
        body.limits = self.limits_of(polygon, floor, z, sides=spans)
        self.bodies.append(body)
        d.take(mask)

    def build_floor(self, layer):
        """Ground, water or a street drawn in perspective: laid down flat."""
        d, z = self.drawing, float(np.mean(layer["depth"]))
        if "line" not in layer or "horizon" not in layer:
            raise PlanError(f"layer '{layer['name']}': a floor needs its far border as a 'line' and the 'horizon' height")
        line = np.float64(layer["line"])
        if line[:, 1].min() <= layer["horizon"] + 2:
            raise PlanError(f"layer '{layer['name']}': the 'horizon' has to be higher on the sheet than the line")
        below = np.vstack([[(0, line[0, 1])], line, [(d.width, line[-1, 1]), (d.width, d.height), (0, d.height)]])
        mask = d.area(below) & ~d.taken
        if self.style == "flat":
            texture = d.redrawn(mask)
        else:
            texture = d.texture(mask)
        strip = texture.image[-max(3, int(12 * d.unit)):]
        near = d.height  # nearer than the sheet the drawn ground is mirrored, then plain
        if layer.get("beyond", "mirror") == "mirror":
            near += 2 * (d.height - line[:, 1].max())
        slab = Floor(line, layer["horizon"], z, np.median(strip.reshape(-1, 3), axis=0), self.view, texture, near)
        self.bodies.append(Body(layer["name"], slab, [0, 0, z], z + 1e-4))
        d.take(d.area(below))

    def limits_of(self, polygon, floor, z, sides):
        """Edges that must never be seen: the bottom, and the cut-off ends."""
        ends = np.roll(polygon, -1, axis=0)
        low = (polygon[:, 1] > floor - 1).astype(int) + (ends[:, 1] > floor - 1)
        outer = [np.isclose(polygon[:, 0], x) & np.isclose(ends[:, 0], x) for x in (polygon[:, 0].min(), polygon[:, 0].max())]
        chosen = (low == 2) | ((low == 1) & sides & (outer[0] | outer[1]))
        return [self.view.place([a, b], z) - [0, 0, z] for a, b in zip(polygon[chosen], ends[chosen])]

    # -- separate things ---------------------------------------------------------------

    def build_shape(self, layer):
        """A separate thing: a crystal, a cloud, a house, a figure, a line."""
        d, z = self.drawing, float(np.mean(layer["depth"]))
        mask = d.select(layer)
        cut = whole = d.extend(mask, layer.get("extend", True))
        if layer.get("cut") in ("line", "exact"):  # the lasso also says where the hidden part goes
            whole = d.extend(d.cut_from_paper(layer), layer.get("extend", True))
            whole.covered = np.zeros_like(whole.covered)
        pale = self.style == "paper" and d.pale(mask)  # a line drawing: mostly bare paper inside
        contours = d.trace(whole, whole.mask, holes=bool(layer.get("holes") or layer.get("all")))
        if not layer.get("all"):
            outer = [c for c in contours if not c[1]]
            contours = contours if layer.get("holes") else outer[:1]
        if not contours:
            raise PlanError(f"layer '{layer['name']}': the shape is too small to cut out")
        contours = [(whole.lengthen(points, 4.0 * max(d.width, d.height), d.zoom), hole) for points, hole in contours]
        thickness = layer.get("thickness", 0.08 if self.style == "flat" else 0.05) * z
        base = None
        if self.style == "flat":
            cut.uncover([points for points, _ in contours], d.zoom, d.rim * d.zoom)
            base = d.colour_at(layer["pick"][0])
            slab = Slab(contours, d.palette[base], self.flat_shade(layer, base), z, thickness, self.view)
            for detail in self.details(cut.mask, cut.labels, base, z, layer.get("relief", 0.03) * z, cut.offset, cut):
                slab.add(detail)
        else:
            layer["pale"] = pale
            texture = d.texture(mask, mirror=not pale, near=True)
            if pale and len(contours) == 1:
                d.redraw_line(texture, contours[0][0], cut)
            slab = self.paper_slab(layer, contours, texture, z, thickness)
            slab.two_sided = True  # what turns around shows its picture again
        everything = np.vstack([c for c, _ in contours])
        middle = (everything.min(axis=0) + everything.max(axis=0)) / 2 if layer.get("all") else contours[0][0].mean(axis=0)
        centre = self.view.place([middle], z)[0] + [0, 0, thickness / 2]
        half = (everything.max(axis=0) - everything.min(axis=0)) / 2 / self.view.width * z
        motion = self.motion_of(layer, centre, half)
        if "break" in layer:
            if "with" in layer:
                raise PlanError(f"layer '{layer['name']}': the way into the next copy cannot ride on another thing")
            self.build_doorway(layer, contours[0][0], slab, centre, motion, base, cut)
        else:
            body = Body(layer["name"], slab, centre, z, motion)
            self.bodies.append(body)
            self.homes[layer["name"]] = body
            if "with" in layer:
                self.riders.append((body, layer["with"]))
        d.take(mask)

    def region_at(self, point, cut, name):
        """Outline and colour of the part of a shape around a point."""
        d = self.drawing
        y, x = ((np.float64(point)[::-1] + cut.offset[::-1]) * d.zoom).astype(int)
        colour = int(cut.labels[y, x])
        for part in pieces((cut.labels == colour) & cut.mask, 6 * d.zoom ** 2):
            if part[y, x]:
                return d.trace(cut, filled(part))[0][0], colour
        raise PlanError(f"layer '{name}': the opening {list(point)} is not a part of the shape")

    def details(self, mask, labels, base, depth, relief, offset, cut=None, level=0):
        """Raised pieces for every spot of another colour inside a mask."""
        d, result = self.drawing, []
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if len(rows) == 0:
            return result
        window = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
        shift = np.array([columns[0], rows[0]]) / d.zoom
        inner, near = mask[window], labels[window]
        other = near.astype(np.int16) != base  # base is -1 when every colour counts
        for spot in pieces(inner & other, d.speck * d.zoom ** 2):
            spot = filled(np.pad(spot, 2))[2:-2, 2:-2]
            if level and (level > 4 or spot.sum() > 0.9 * inner.sum()):
                continue  # only the uneven border of the spot around it
            rim = spot & ~shrink(spot, 1.5 * d.zoom)  # what is inside becomes its own detail
            colour = int(np.bincount(near[rim & other], minlength=1).argmax())
            if cut is not None and cut.covered[window].any():
                part = np.zeros_like(cut.mask)
                part[window] = spot
                found = d.trace(cut, part)
            else:
                found = [(p + shift - offset, hole) for p, hole in outlines(np.pad(spot, 2), d.zoom, d.unit)]
                found = [(p - 2 / d.zoom, hole) for p, hole in found]
            if not found:
                continue
            slab = Slab(found[:1], d.palette[colour], d.shade(colour), depth - relief, relief, self.view)
            slab.outline = found[0][0]
            for child in self.details(spot, near, colour, depth - relief, relief, np.asarray(offset) - shift, level=level + 1):
                slab.add(child)
            result.append(slab)
        return result

    def flat_shade(self, layer, base):
        if "side" in layer:
            return self.drawing.palette[self.drawing.colour_at(layer["side"])].astype(np.float64)
        return self.drawing.shade(base)

    def paper_slab(self, layer, contours, texture, depth, thickness, funnel=None):
        """A board covered with a piece of the picture."""
        d, side = self.drawing, layer.get("side")
        if side is None:
            side = "paper" if layer.get("pale", layer.get("cut") == "wrap") else "picture"
        if side == "picture":
            colour, shade = d.beside(texture, 0.92), d.beside(texture, 0.62)
        else:
            tone = np.float64(d.paper) if side == "paper" else np.float64(d.image[d.check(side)])
            colour, shade = tone * 0.92, tone * 0.72
        return Slab(contours, colour, shade, depth, thickness, self.view, texture, funnel)

    # -- movement ------------------------------------------------------------------------

    def motion_of(self, layer, home, half=(0.5, 0.5)):
        """All the moves of a layer. `half`: half its width and height in space."""
        name, motion = layer["name"], []
        if "turn" in layer:
            motion.append(Turn(layer["turn"]))
        if "sway" in layer:
            s = layer["sway"]
            period = s.get("period", 2.4)
            if self.plan.get("loop", True):  # a whole number of swings per loop
                period = self.length / max(1, round(self.length / period))
            shift = np.asarray(s.get("shift", [0, 0, 0]), np.float64) * home[2]
            motion.append(Sway(s.get("angle", [0, 0, 0]), period, shift, s.get("phase", 0.0)))
        if "dodge" in layer:
            motion.append(Dodge(layer["dodge"], home, self.camera, home[2]))
        for order in layer.get("act", []):
            if order.get("do") not in MOVES:
                raise PlanError(f"layer '{name}': unknown move {order.get('do')!r}, choose from {', '.join(MOVES)}")
            try:
                motion.append(make_move(order, home, half, home[2], self.view))
            except TypeError as error:
                raise PlanError(f"layer '{name}', move '{order['do']}': {str(error).split(') ')[-1]}")
            self.events.append((float(order.get("t", 1.0)), f"{name}: {order['do']}"))
        trip = None
        if "travel" in layer:
            trip = Travel([(k["t"], self.view.place([k["to"]], k["depth"])[0]) for k in layer["travel"]], home)
        if "meet" in layer:
            trip = Travel(self.meeting(layer["meet"]), home)
        if "follow" in layer:
            if layer["follow"] not in self.trips:
                raise PlanError(f"layer '{name}' follows '{layer['follow']}', which has no 'travel' or 'meet' above it")
            trip = self.trips[layer["follow"]]
        if trip is not None:
            self.trips[name] = trip
            motion.append(trip)
        return motion

    def meeting(self, meet):
        """Keys that bring a thing onto the path, so the camera flies through it."""
        early, late = meet["t"] - meet.get("lead", 1.6), meet["t"]
        before, after = self.camera.place_at(early), self.camera.place_at(late)
        ahead = (after - before) / np.linalg.norm(after - before)
        return [(early, before + ahead * meet.get("distance", 1.5)), (late, after)]

    # -- the way into the next copy ----------------------------------------------------------

    def build_doorway(self, layer, polygon, slab, centre, motion, base, cut):
        """A thing whose front shatters, falls out or swings open like a door.

        "opening" is a share of the whole shape, or a point inside the part
        that opens (flat style), or a lasso around that part (paper style).
        """
        if self.doorway is not None:
            raise PlanError("only one layer can have 'break'")
        z, b, name = float(np.mean(layer["depth"])), layer["break"], layer["name"]
        style, start = b.get("style", "shatter"), float(b["t"])
        if style not in ("shatter", "fall", "swing"):
            raise PlanError(f"layer '{name}': break style has to be shatter, fall or swing")
        opening, face = b.get("opening", 0.9), base
        spare = copy.deepcopy(slab.children)  # Body() below moves the slab itself
        frame_details = []
        if isinstance(opening, (int, float)):
            middle = polygon.mean(axis=0)
            inner = middle + (polygon - middle) * opening
        elif isinstance(opening[0], (int, float)):
            inner, face = self.region_at(opening, cut, name)
            inside = [cv2.pointPolygonTest(np.float32(inner), d.outline.mean(axis=0).tolist(), False) > 0 for d in spare]
            frame_details = [d for d, i in zip(spare, inside) if not i]
            leaves = [d for d, i in zip(spare, inside) if i]
            spare = [c for d in leaves for c in d.children]  # the leaf itself is that part
        else:
            hole = self.drawing.select({"name": name, "lasso": opening, "cut": b.get("cut")}, again=True)
            inner = outlines(hole, self.drawing.zoom, self.drawing.unit, smooth=2.4)[0][0]
        depth = b.get("tunnel", 0.07) * z
        plate = layer.get("thickness", 0.05) * z if style == "shatter" else 0.012 * z

        def board(contours, thickness, colour, funnel=None):
            if self.style == "paper":
                return self.paper_slab(layer, contours, slab.texture, z, thickness, funnel)
            return Slab(contours, self.drawing.palette[colour], self.flat_shade(layer, colour), z, thickness, self.view, funnel=funnel)

        whole = Body(name, slab, centre, z, motion)
        whole.until = start - {"shatter": 0.4, "swing": 0.2, "fall": 0.0}[style]  # until then it is one piece
        ring = board([(polygon, False), (inner, True)], depth, base, funnel=0.93)
        for detail in frame_details:
            ring.add(detail)
        shell = Body(f"{name} (shell)", ring, centre, z, motion)
        shell.since = whole.until
        self.bodies += [whole, shell]
        self.events.append((start, f"{name}: {style}"))
        self.doorway = dict(body=shell, name=name, opens=whole.until, depth=depth, contour=self.view.place(inner, z) - centre)
        size = np.ptp(polygon, axis=0).mean() / self.view.width * z

        def fragment(part, at, order, own, lift=0.0):
            piece = Piece(f"{name} (piece)", part, at, order, centre, motion, own, lift)
            piece.since = whole.until
            self.bodies.append(piece)
            return piece

        if style != "shatter":  # one leaf that carries all its details
            leaf = board([(inner, False)], plate, face)
            leaf.two_sided = leaf.texture is not None  # a door is painted on both sides
            for detail in spare:
                leaf.add(detail)
            at = self.view.place([inner.mean(axis=0)], z)[0]
            low, high = self.view.place([inner.min(axis=0), inner.max(axis=0)], z)
            half = (high - low) / 2
            if style == "swing":
                hinge = b.get("hinge", "left")
                if hinge not in HINGES:
                    raise PlanError(f"layer '{name}': hinge has to be left, right, top or bottom")
                (sx, sy), axis = HINGES[hinge]
                own = Swing(start, [sx * half[0], sy * half[1], 0], axis, b.get("angle", 118), b.get("seconds", 0.5))
            else:
                own = Drop(start, [-0.8 * half[0], -0.8 * half[1], 0], -1, z, b.get("hang", 0.3), b.get("gravity", 3.2))
            fragment(leaf, at, z - 0.001, own)
            return

        def burst(at, power):
            away = (at - centre)[:2] / size
            jitter = self.random.uniform(-0.25, 0.25, 2)
            direction = np.array([*(away * 1.7 + jitter), -self.random.uniform(0.5, 1.0)]) * size * power
            spin = self.random.uniform(-1, 1, 3) * b.get("spin", 160)
            return direction, spin

        power, gravity = b.get("power", 0.9), b.get("gravity", 0.5) * size
        for part in shatter(inner if face != base else polygon, b.get("pieces", 24), self.random):
            at = self.view.place([part.mean(axis=0)], z)[0] + [0, 0, plate / 2]
            moment = start + self.random.uniform(0, 0.22)
            piece = fragment(board([(part, False)], plate, face), at, z - 0.001, None)
            self.throw(piece, lambda: Shard(moment, *burst(at, power), gravity))
        for detail in spare:
            at = self.view.place([detail.outline.mean(axis=0)], z)[0]
            moment = start - 0.35 + self.random.uniform(0, 0.3)
            piece = fragment(detail, at, z - 0.002, None, lift=0.25 * size)
            self.throw(piece, lambda: Shard(moment, *burst(at, power * 1.25), gravity))

    def throw(self, piece, fresh):
        """Find a way for a fragment that misses the camera: a piece that goes
        through the lens fills the frame with one colour for a blink."""
        for strength in np.linspace(1.0, 2.2, 40):
            piece.own = fresh()
            piece.own.direction[:2] *= strength
            if self.hits_lens(piece) is None:
                return

    def hits_lens(self, body, margin=0.05):
        """The moment when the camera goes through the face of a body, or None."""
        face, before = np.float32(body.slab.front[:body.slab.sizes[0]]), None
        outline = face[:, :2].copy()
        for time in np.arange(max(body.since, 0.0), max(body.since, 0.0) + 2.5, 1 / 60):
            turn, position = body.pose(time)
            here = (self.camera.place_at(time) - position) @ turn - [0, 0, face[0, 2]]
            if before is not None and (here[2] > 0) != (before[2] > 0):
                spot = before + (here - before) * before[2] / (before[2] - here[2])
                if cv2.pointPolygonTest(outline, (float(spot[0]), float(spot[1])), True) > -margin * body.order:
                    return time
            before = here
        return None
