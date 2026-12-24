"""Reading a drawing and cutting shapes out of it.

Two styles:
  flat   even colours (Paint art, posters, logos, maps). Shapes are found by
         colour and redrawn as clean outlines.
  paper  anything with texture (ink, crayon, pencil, paint). Shapes are cut
         out of the picture itself, like a paper theatre.

Nothing is invented: what a front shape used to hide is filled with the
neighbouring colours, lines and grain of the same drawing.
"""
import cv2
import numpy as np

from outlines import filled, finish_hidden, outline, outlines, pieces

LARGEST_MASK = 3200  # masks are enlarged up to this size, at most four times
MOST_COLOURS = 48  # flat style: more than this is a painting, not even colours


class PlanError(SystemExit):
    """A mistake in the plan, explained in one line."""

    def __init__(self, text):
        super().__init__(f"plan: {text}")


def load_image(path):
    """Read an image as RGB uint8. Transparent pixels are put on white."""
    try:
        data = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    except FileNotFoundError:
        data = None
    if data is None:
        raise SystemExit(f"Cannot read image: {path}")
    if data.dtype != np.uint8:
        data = (data / (np.iinfo(data.dtype).max / 255)).astype(np.uint8)
    if data.ndim == 2:
        return cv2.cvtColor(data, cv2.COLOR_GRAY2RGB)
    if data.shape[2] == 4:
        alpha = data[..., 3:].astype(np.float32) / 255
        data = (data[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def to_lab(image):
    return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


# ------------------------------------------------------------ colours of a map

def evenness(image):
    """Share of the picture without any grain: 1 for a clean PNG of flat art,
    about 0.5 for a small JPEG of it, near 0 for paper, pencil and paint."""
    kernel = np.ones((3, 3), np.uint8)
    spread = (cv2.dilate(image, kernel).astype(int) - cv2.erode(image, kernel)).max(axis=2)
    return float((spread <= 1).mean()), spread


def is_clean(image):
    """Crisp digital art, as opposed to art with the smears of JPEG along edges."""
    _, spread = evenness(image)
    smeared = ((spread > 1) & (spread < 24)).sum()
    return smeared < 0.6 * max((spread >= 24).sum(), 1)


def find_palette(image, max_colours=MOST_COLOURS, min_pixels=20):
    """List the flat colours of the drawing, most used first.

    Only pixels in calm places are counted, so the blur that JPEG leaves
    along edges does not create false colours.
    """
    _, spread = evenness(image)
    merge_distance = 16 if is_clean(image) else 34  # JPEG smears colours, PNG does not
    pixels = image[spread < 24].astype(int)
    keys = (pixels // 8) @ np.array([4096, 64, 1])
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    means = np.stack([np.bincount(inverse, pixels[:, c]) / counts for c in range(3)], axis=1)
    centres, weights = [], []
    for i in np.argsort(-counts):
        if centres:
            distance = np.linalg.norm(np.array(centres) - means[i], axis=1)
            nearest = distance.argmin()
            if distance[nearest] < merge_distance:
                weights[nearest] += counts[i]
                continue
        centres.append(means[i])
        weights.append(counts[i])
    kept = sorted(((w, i) for i, w in enumerate(weights) if w >= min_pixels), reverse=True)
    return np.array([centres[i] for _, i in kept[:max_colours]]).round().astype(np.uint8)


def colour_map(image, palette):
    """Give every pixel the number of its palette colour.

    Pixels that match no colour well (blurred edges) take the colour of the
    nearest pixel that does.
    """
    labels, nearest = np.zeros(image.shape[:2], int), np.full(image.shape[:2], np.inf, np.float32)
    for index, colour in enumerate(palette):
        distance = np.linalg.norm(image.astype(np.float32) - colour, axis=2)
        labels[distance < nearest] = index
        nearest = np.minimum(nearest, distance)
    close = nearest < (14 if is_clean(image) else 30)
    brush = np.ones((2, 2) if max(labels.shape) < 1000 else (3, 3), np.uint8)
    sure = np.zeros(labels.shape, bool)
    for index in range(len(palette)):
        # Drop hairlines and specks: the mix of two colours along an edge can
        # look like a third one.
        own = ((labels == index) & close).astype(np.uint8)
        own = cv2.morphologyEx(own, cv2.MORPH_OPEN, brush)
        _, zones, stats, _ = cv2.connectedComponentsWithStats(own, connectivity=4)
        big = stats[:, 4] >= 12
        big[0] = False
        sure |= big[zones]
    return labels[nearest_index(sure)]


def nearest_index(mask):
    """For every pixel, the (rows, columns) of the closest True pixel."""
    _, zones = cv2.distanceTransformWithLabels(
        (~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    rows, columns = np.nonzero(mask)
    row_of, column_of = np.zeros(zones.max() + 1, int), np.zeros(zones.max() + 1, int)
    row_of[zones[rows, columns]] = rows
    column_of[zones[rows, columns]] = columns
    return row_of[zones], column_of[zones]


def enlarge(labels, colours, zoom):
    """Enlarge the colour map with smooth borders instead of pixel stairs."""
    size = (labels.shape[1] * zoom, labels.shape[0] * zoom)
    best = np.full(size[::-1], -1, np.float32)
    result = np.zeros(size[::-1], np.uint8)
    for index in range(colours):
        layer = cv2.resize((labels == index).astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
        layer = cv2.GaussianBlur(layer, (0, 0), max(zoom, 1.5) * 0.42)
        better = layer > best
        result[better] = index
        best[better] = layer[better]
    return result


# -------------------------------------------------------- filling hidden places

def spread(image, known):
    """Carry known colours into unknown places, softer with distance."""
    levels = [(image.astype(np.float32) * known[..., None], known.astype(np.float32))]
    while min(levels[-1][1].shape) > 3:
        colour, weight = levels[-1]
        levels.append((cv2.pyrDown(colour), cv2.pyrDown(weight)))
    result = None
    for colour, weight in levels[::-1]:
        here = colour / np.maximum(weight, 1e-4)[..., None]
        if result is None:
            result = here
        else:
            trust = np.clip(weight * 1.0, 0, 1)[..., None]
            result = here * trust + cv2.pyrUp(result, dstsize=weight.shape[::-1]) * (1 - trust)
    return result


def grain_of(image, known, unit):
    """The unevenness of the paper, taken from a calm part of the drawing."""
    height, width = known.shape
    fine = image.astype(np.float32) - cv2.GaussianBlur(image.astype(np.float32), (0, 0), 3 * unit)
    for size in (48, 30, 18, 10):  # the largest square without any border in it
        side = int(min(size * unit, height // 3, width // 3))
        usable = cv2.erode(known.astype(np.uint8), np.ones((side, side), np.uint8), borderValue=0) > 0
        if usable.any():
            break
    else:
        return np.zeros_like(fine)
    busy = cv2.boxFilter((fine ** 2).sum(axis=2), -1, (side, side))
    y, x = np.unravel_index(np.where(usable, busy, np.inf).argmin(), busy.shape)
    y, x = int(np.clip(y - side // 2, 0, height - side)), int(np.clip(x - side // 2, 0, width - side))
    patch = fine[y:y + side, x:x + side]
    return np.pad(patch, ((0, max(height - side, 0)), (0, max(width - side, 0)), (0, 0)), mode="symmetric")


def without_marks(image, known, unit):
    """The known places without letters and lines that stand on an even ground.

    They must not go on where something else was lifted off. On crayon and
    paint every pixel is uneven, so there nothing counts as a mark.
    """
    size = tuple(max(8, int(side / (4 * unit))) for side in known.shape[::-1])  # a wide blur needs no detail
    weight = cv2.resize(known.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    colour = cv2.resize(image.astype(np.float32) * known[..., None], size, interpolation=cv2.INTER_AREA)
    weight, colour = cv2.GaussianBlur(weight, (0, 0), 3.5), cv2.GaussianBlur(colour, (0, 0), 3.5)
    around = cv2.resize(colour / np.maximum(weight, 1e-3)[..., None], known.shape[::-1], interpolation=cv2.INTER_LINEAR)
    off = np.linalg.norm(image - around, axis=2)
    marks = known & (off > max(30.0, 4.0 * float(np.median(off[known]))))
    calm = known & ~grow(marks, 2.5 * unit)
    return calm if calm.sum() > 0.35 * known.sum() else known


def continue_picture(image, known, unit, mirror=True):
    """Fill unknown places from the known ones of the same drawing."""
    if known.all():
        return image
    if not known.any():
        return image
    calm = without_marks(image, known, unit)
    result = spread(image, calm) + grain_of(image, calm, unit)
    if mirror:  # close to the edge of a shape its own strokes simply go on
        rows, columns = nearest_index(known)
        y, x = np.mgrid[0:known.shape[0], 0:known.shape[1]]
        far = np.hypot(rows - y, columns - x)
        back_y, back_x = 2 * rows - y, 2 * columns - x
        inside = (back_y >= 0) & (back_y < known.shape[0]) & (back_x >= 0) & (back_x < known.shape[1])
        back_y, back_x = np.where(inside, back_y, rows), np.where(inside, back_x, columns)
        good = calm[back_y, back_x]
        share = np.clip(1.5 - far / (28 * unit), 0, 1) * good
        result = result * (1 - share[..., None]) + image[back_y, back_x] * share[..., None]
    return np.where(known[..., None], image, np.clip(result, 0, 255)).astype(np.uint8)


class Texture:
    """A picture with its place in the drawing: pixel = (point - corner) * zoom."""

    def __init__(self, image, corner=(0, 0), zoom=1.0):
        self.image, self.corner, self.zoom = np.ascontiguousarray(image), corner, zoom


# --------------------------------------------------------------------- shapes

class Cut:
    """A shape found in the drawing, continued past the edge of the sheet."""

    def __init__(self, mask, offset, labels=None, covered=None, straight=()):
        self.mask, self.offset, self.labels, self.covered = mask, offset, labels, covered
        self.straight = straight  # sides where a stem or a line simply goes on

    def uncover(self, contours, zoom, rim):
        """Count what a nearer thing hides inside the outline to the shape."""
        inside = np.zeros(self.mask.shape, np.uint8)
        shifted = [np.int32(np.round((np.clip(points + self.offset, -1e4, 2e4) * zoom - 0.5) * 16)) for points in contours]
        cv2.fillPoly(inside, shifted, 1, cv2.LINE_8, 4)
        near = grow(self.covered, rim)
        own = self.mask & ~near
        if own.any() and self.labels is not None:  # and it is painted like the rest of the shape
            hidden = near & (inside > 0)
            self.labels = np.where(hidden, self.labels[nearest_index(own)], self.labels)
        self.mask = self.mask | (self.covered & (inside > 0))

    def lengthen(self, points, by, zoom):
        """Move the far ends of such lines out of sight."""
        points = points.copy()
        for axis, side, reach, runs in self.straight:
            along, across = points[:, 1 - axis], points[:, axis]
            end = self.mask.shape[axis] / zoom - self.offset[1 - axis]
            far = np.flatnonzero(along < 4 - reach if side == 0 else along > end - 4)
            for i in far:
                slope = min(runs, key=lambda run: abs(run[0] + run[1] * reach - across[i]))[1]
                along[i] += by if side else -by
                across[i] += slope * by
        return points


class Drawing:
    def __init__(self, path, style="flat", paper=None):
        self.image, self.style = load_image(path), style
        self.height, self.width = self.image.shape[:2]
        largest = max(self.height, self.width)
        if style == "flat":
            self.unit = 1.0
            self.zoom = int(np.clip(LARGEST_MASK // largest, 1, 4))
            self.palette = find_palette(self.image)
            self.rim, self.speck = (2.0, 6) if is_clean(self.image) else (4.0, 24)  # what JPEG blends and spoils
            self.small = colour_map(self.image, self.palette)
            self.labels = enlarge(self.small, len(self.palette), self.zoom)
        else:
            self.unit = max(1.0, largest / 640)
            self.zoom = 2 if largest <= 900 else 1
            self.paper = self.image[int(paper[1]), int(paper[0])] if paper else paper_colour(self.image)
            soft = cv2.bilateralFilter(self.image, 5, 24, 3)
            self.away = np.linalg.norm(to_lab(soft) - to_lab(np.uint8([[self.paper]])), axis=2)
        self.taken = np.zeros((self.height * self.zoom, self.width * self.zoom), bool)
        # In the paper style: which nearer thing a pixel belongs to, exactly and
        # with the rim where its paint may spread. 0 = nobody.
        self.solid, self.rims = (np.zeros(self.taken.shape, np.uint8) for _ in range(2))
        self.in_front = None  # what covers the shape selected last

    # -- where things are ----------------------------------------------------

    def check(self, point, what="point"):
        x, y = float(point[0]), float(point[1])
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise PlanError(f"{what} {list(point)} is outside the drawing ({self.width} x {self.height})")
        return int(y), int(x)

    def colour_at(self, point):
        return int(self.small[self.check(point)])

    def area(self, polygon):
        """Mask of a polygon given in drawing pixels."""
        mask = np.zeros(self.taken.shape, np.uint8)
        points = np.float64(polygon).reshape(-1, 2).copy()
        points[points < 1.5] = -3  # a point on the edge of the sheet means all the way
        points = np.where(points > [self.width - 2.5, self.height - 2.5], points + 5, points)
        points = (points - 0.5) * self.zoom
        cv2.fillPoly(mask, [np.int32(np.round(points * 16))], 1, cv2.LINE_8, 4)
        return mask > 0

    # -- choosing a shape ------------------------------------------------------

    def select(self, layer, again=False):
        """Mask of the visible part of a layer (`again`: may be used already)."""
        name = layer["name"]
        if self.style == "paper":
            if "lasso" not in layer:
                raise PlanError(f"layer '{name}': in the paper style a shape needs a 'lasso'")
            mask = self.cut_from_paper(layer)
            # Only what really touches a shape can hide a part of it.
            near = np.unique(self.solid[grow(mask, 2 * self.unit * self.zoom)])
            self.in_front = np.isin(self.rims, near[near > 0])
            mask = mask if again else mask & ~self.taken
        else:
            if "pick" not in layer:
                raise PlanError(f"layer '{name}': in the flat style a shape needs a 'pick'")
            wanted = np.isin(self.labels, [self.colour_at(p) for p in layer["pick"]]) & ~self.taken
            if "lasso" in layer:
                wanted &= self.area(layer["lasso"])
            _, zones, stats, _ = cv2.connectedComponentsWithStats(wanted.astype(np.uint8), connectivity=4)
            if layer.get("all"):
                chosen = [i for i in range(1, len(stats)) if stats[i, 4] >= 20 * self.zoom ** 2]
            else:
                at = [self.check(p) for p in layer["pick"]]
                chosen = {int(zones[int((y + 0.5) * self.zoom), int((x + 0.5) * self.zoom)]) for y, x in at} - {0}
            mask = np.isin(zones, list(chosen))
            if not layer.get("holes", bool(layer.get("all"))):
                # A frame stays closed where a nearer thing lies across it.
                whole = filled(mask | self.taken) & ~filled(self.taken)
                _, zones = cv2.connectedComponents((whole | mask).astype(np.uint8), connectivity=4)
                mask = (filled(mask) | np.isin(zones, np.unique(zones[mask]))) & ~self.taken
        if mask.sum() < 20 * self.zoom ** 2:
            raise PlanError(f"layer '{name}': nothing found there (already used by a layer above it?)")
        return mask

    def cut_from_paper(self, layer):
        """Scissors: the lasso is rough, the cut follows the drawing."""
        lasso = self.area(layer["lasso"])
        how = layer.get("cut")
        size = max(self.height, self.width) * self.zoom
        unit = self.unit * self.zoom
        away = cv2.resize(self.away, self.taken.shape[::-1], interpolation=cv2.INTER_LINEAR)
        if how in (None, "wrap"):  # even ground visible around the thing -> shrink to the thing
            ring = lasso & ~shrink(lasso, 0.012 * size)
            around = self.ground(ring, away)
            if around is not None:
                how, away = "wrap", around
            elif how is None:
                how = "line" if self.pale(lasso) else "edge"
        layer["cut"] = how
        if how == "exact":
            return lasso
        if how == "line":  # take in the whole stroke the lasso runs along
            stroke = (away > layer.get("ink", 12)) & grow(lasso, layer.get("slack", 0.007) * size)
            body = filled(lasso | stroke).astype(np.uint8)
            return cv2.morphologyEx(body, cv2.MORPH_OPEN, disc(2.5 * unit)) > 0
        if how == "edge":
            return self.snap(lasso, layer.get("slack", 0.025) * size)
        ink = (away > layer.get("ink", 12)) & lasso
        whole = self.body_of(ink, lasso, layer, size, unit)
        own = self.body_of(self.without_strangers(ink & (self.solid == 0), lasso), lasso, layer, size, unit)
        # Walls that houses share: without its neighbour's line the shape falls apart.
        return whole if (whole & ~self.taken).sum() > 1.5 * (own & ~self.taken).sum() else own

    def body_of(self, ink, lasso, layer, size, unit):
        """Ink -> the thing it draws: small gaps closed, the inside filled."""
        if not layer.get("all"):  # the edge of the sheet closes open shapes
            frame = np.zeros_like(ink)
            frame[[0, -1]], frame[:, [0, -1]] = True, True
            ink |= frame & lasso
        closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, disc(layer.get("gap", 0.006) * size))
        body = closed if layer.get("holes") else filled(closed)
        body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, disc(1.0 * unit)) > 0
        parts = pieces(body, 30 * unit ** 2)
        if not parts:
            return np.zeros_like(lasso)
        largest = parts[0].sum()
        keep = [p for p in parts if layer.get("all") or p.sum() > 0.05 * largest]
        return grow(np.any(keep, axis=0), 0.8 * unit)

    def without_strangers(self, ink, lasso):
        """Drop bits of neighbours: small parts that the lasso itself cuts off,
        and the thin rest of paint around things that are cut out already."""
        count, zones, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        rim = lasso & ~shrink(np.pad(lasso, 1, mode="edge"), 1.5)[1:-1, 1:-1]  # not the edge of the sheet
        cut_off = np.unique(zones[rim & ink])
        inside = np.bincount(zones[self.rims > 0], minlength=count)
        rest = [i for i in range(1, count) if inside[i] > 0.9 * stats[i, 4]]
        largest = max((stats[i, 4] for i in range(1, count) if i not in rest), default=0)
        strangers = rest + [i for i in cut_off if i and stats[i, 4] < 0.25 * largest]
        return ink & ~np.isin(zones, strangers) if strangers else ink

    def ground(self, ring, away):
        """How far every pixel is from what the thing lies on: the paper, or an
        evenly coloured card. None if the lasso does not run over even ground."""
        if (away[ring] < 9).mean() > 0.3:
            return away
        ring = ring & ~self.taken
        if not ring.any():
            return None
        image = cv2.resize(self.image, ring.shape[::-1], interpolation=cv2.INTER_LINEAR)
        colour = np.median(image[ring], axis=0)
        distance = np.linalg.norm(to_lab(cv2.bilateralFilter(image, 5, 24, 3)) - to_lab(np.uint8([[colour]])), axis=2)
        return distance if (distance[ring] < 7).mean() > 0.6 else None

    def snap(self, lasso, slack):
        """Move a rough outline to the nearest real border (GrabCut)."""
        scale = min(1.0, 640 / max(lasso.shape))
        size = (int(lasso.shape[1] * scale), int(lasso.shape[0] * scale))
        small = cv2.resize(self.image, size, interpolation=cv2.INTER_AREA)
        rough = cv2.resize(lasso.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        band = max(2.0, slack * scale)
        marks = np.where(rough, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        marks[shrink(rough, band)] = cv2.GC_FGD
        marks[~grow(rough, band)] = cv2.GC_BGD
        if (marks == cv2.GC_FGD).any() and (marks == cv2.GC_BGD).any():
            cv2.setRNGSeed(1)
            cv2.grabCut(small, marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        found = np.isin(marks, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
        found = cv2.resize(cv2.GaussianBlur(found, (0, 0), 1.2), lasso.shape[::-1], interpolation=cv2.INTER_CUBIC) > 0.5
        parts = pieces(filled(found))
        return parts[0] if parts else lasso

    def snap_line(self, line, slack):
        """Move a rough horizon onto the strongest edge near it."""
        line = np.float64(line)
        if (np.diff(line[:, 0]) <= 0).any():
            return line
        soft = to_lab(cv2.GaussianBlur(self.image, (0, 0), 1.2 * self.unit))
        edge = np.abs(cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)).sum(axis=2)
        nearer = cv2.resize(self.taken.astype(np.uint8), edge.shape[::-1], interpolation=cv2.INTER_AREA) > 0
        edge[grow(nearer, 3 * self.unit)] = 0  # borders of nearer things do not count
        step = max(1, int(self.unit))
        xs = np.arange(max(0, int(line[0, 0])), min(self.width, int(line[-1, 0]) + 1), step)
        middle = np.interp(xs, line[:, 0], line[:, 1])
        reach = int(max(4, slack))
        offsets = np.arange(-reach, reach + 1)
        rows = np.clip(middle[:, None] + offsets, 0, self.height - 1).astype(int)
        gain = edge[rows, xs[:, None]]
        gain = gain / (np.percentile(gain, 95) + 1e-6) - 0.15 * np.abs(offsets) / reach
        total, back = gain[0].copy(), []
        for column in gain[1:]:  # best path through the band, column by column
            around = np.stack([np.r_[-9, total[:-1]] - 0.12, total, np.r_[total[1:], -9] - 0.12])
            choice = around.argmax(axis=0)
            back.append(choice)
            total = around.max(axis=0) + column
        k = int(total.argmax())
        path = [k]
        for choice in back[::-1]:
            k = int(np.clip(k + choice[k] - 1, 0, len(offsets) - 1))
            path.append(k)
        y = middle + offsets[np.array(path[::-1])]
        return np.column_stack([xs, y])

    # -- outlines ----------------------------------------------------------------

    def extend(self, mask, wanted=True):
        """Carry a shape that runs off the sheet on, so it does not end in mid-air.

        A wide shape goes on as its mirror image. A stem, a pole or a leg goes
        on straight, or its other end would appear a second time.
        """
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        height, width = mask.shape
        tall, broad = rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1
        pad, straight = [[0, 0], [0, 0]], []
        for axis, side, edge, across, reach in (
                (0, 0, mask[0], broad, rows[-1] + 1), (0, 1, mask[-1], broad, height - rows[0]),
                (1, 0, mask[:, 0], tall, columns[-1] + 1), (1, 1, mask[:, -1], tall, width - columns[0])):
            if wanted and edge.sum() > 3 * self.zoom:
                pad[axis][side] = int(reach)
                if edge.sum() < 0.45 * across:
                    straight.append((axis, side, int(reach)))
        (top, bottom), (left, right) = pad

        stems = {(axis, side): stem_runs(mask if axis == 0 else mask.T, side, int(30 * self.zoom)) for axis, side, _ in straight}

        def extended(sheet):
            wide = np.pad(sheet, pad, mode="symmetric")
            for axis, side, reach in straight:
                view, flat = (wide, sheet) if axis == 0 else (wide.T, sheet.T)
                across = pad[1 - axis][0]
                border = flat[0] if side == 0 else flat[-1]
                area = view[:reach] if side == 0 else view[-reach:]
                if sheet.dtype == bool:
                    area[:] = False
                for start, end, slope in stems[axis, side]:
                    for step in range(1, reach + 1):
                        at = across + start + int(round(slope * step))
                        low, high = max(at, 0), min(at + end - start, view.shape[1])
                        if low < high:
                            area[reach - step if side == 0 else step - 1, low:high] = border[start + low - at:start + high - at]
            return wide

        wide = extended(mask)
        if top or bottom or left or right:
            _, zones = cv2.connectedComponents(wide.astype(np.uint8), connectivity=4)
            home = np.unique(zones[top:top + height, left:left + width])
            wide = wide & np.isin(zones, home)
        labels, covered = None, self.taken if self.in_front is None else self.in_front
        if self.style == "flat":  # under a nearer thing its surroundings go on
            labels = self.labels
            if covered.any():  # (without the thin rim that the nearer thing leaves behind)
                labels = labels[nearest_index(~grow(covered, self.rim * self.zoom))]
            labels = extended(labels)
        covered = extended(covered)
        straight = [(axis, side, reach / self.zoom,
                     [((start + end) / 2 / self.zoom, slope) for start, end, slope in stems[axis, side]]) for axis, side, reach in straight]
        return Cut(wide, np.array([left, top]) / self.zoom, labels, covered, straight)

    def trace(self, cut, mask, holes=False):
        """Outlines of a mask that belongs to a cut, hidden parts completed."""
        smooth, by_hand = (1.6, False) if self.style == "flat" else (2.4, True)
        hidden = cut.covered.any()
        under = grow(cut.covered, 1.5 * self.unit * self.zoom) if hidden else cut.covered
        if hidden and not holes:
            whole = mask | (self.guess_hidden(mask) & under)
            if len(pieces(whole)) < len(pieces(mask)):
                mask = whole  # the parts belong together under the nearer thing
            polygon = outline(mask, self.zoom, self.unit, smooth)
            if len(polygon) >= 3:
                touching = self.touches(cut, polygon)
                done = finish_hidden(polygon, touching, self.unit)
                if done is not polygon:
                    return [(done - cut.offset, False)]
                if not touching.any():
                    return [(outline(mask, self.zoom, self.unit, smooth, by_hand) - cut.offset, False)]
        if hidden:
            mask = mask | (self.guess_hidden(mask) & under)
        found = outlines(mask, self.zoom, self.unit, holes, smooth, by_hand)
        return [(points - cut.offset, is_hole) for points, is_hole in found]

    def touches(self, cut, polygon):
        """Which points of an outline lie on the border of a nearer shape."""
        far = cv2.distanceTransform((~cut.covered).astype(np.uint8), cv2.DIST_L2, 5)
        rows = np.clip((polygon[:, 1] * self.zoom).astype(int), 0, far.shape[0] - 1)
        columns = np.clip((polygon[:, 0] * self.zoom).astype(int), 0, far.shape[1] - 1)
        return far[rows, columns] < 2.2 * self.unit * self.zoom

    def guess_hidden(self, mask):
        """Bridge gaps in a shape: a line goes on under the thing that crosses it."""
        scale = 400 / (max(self.width, self.height) * self.zoom)
        small = cv2.resize(mask.astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        reach = int(0.1 * 400)
        small = np.pad(small, reach)
        closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, disc(reach / 2.2))
        for angle in range(0, 180, 12):  # thin lines need a ruler, not a disc
            ruler = np.zeros((reach + 1, reach + 1), np.uint8)
            way = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * reach / 2
            ends = np.round(reach / 2 + np.array([-way, way])).astype(int)
            cv2.line(ruler, tuple(map(int, ends[0])), tuple(map(int, ends[1])), 1)
            closed = np.maximum(closed, cv2.morphologyEx(small, cv2.MORPH_CLOSE, ruler))
        closed = closed[reach:-reach, reach:-reach]
        return cv2.resize(closed, mask.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5

    # -- colours and textures ------------------------------------------------------

    def shade(self, index):
        """Colour for side walls: the nearest darker colour of this drawing."""
        lab = to_lab(self.palette[None])[0]
        own = lab[index]
        best, best_cost = self.palette[index] * (0.66 if own[0] < 85 else 0.8), 62.0
        for i in range(len(lab)):
            fall = own[0] - lab[i, 0]
            cost = np.linalg.norm(lab[i, 1:] - own[1:]) + 0.8 * abs(fall - 22)
            if np.linalg.norm(own[1:]) > 10 and np.linalg.norm(lab[i, 1:]) < 8:
                continue  # a coloured thing never gets plain grey sides
            if np.linalg.norm(own[1:]) < 8 and np.linalg.norm(lab[i, 1:]) > 10:
                continue  # and a white or grey thing never gets coloured ones
            if fall > 8 and cost < best_cost:
                best, best_cost = self.palette[i], cost
        return np.float64(best)

    def pale(self, mask):
        """Is this a line drawing with nothing but paper between the lines?"""
        small = cv2.resize(mask.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_AREA) > 0
        return bool((self.away[small] < 9).mean() > 0.5)

    def texture(self, mask, mirror=True, near=False):
        """The picture of one layer; everything outside `mask` is continued.

        `near`: only the surroundings of the mask, which is enough for a thing.
        """
        small = cv2.resize(mask.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_AREA) > 0
        small = shrink(small, 0.6 * self.unit)
        left, top, right, bottom = 0, 0, self.width, self.height
        if near and small.any():
            margin = int(0.2 * max(self.width, self.height))
            rows, columns = np.flatnonzero(small.any(axis=1)), np.flatnonzero(small.any(axis=0))
            left, right = max(columns[0] - margin, 0), min(columns[-1] + margin, self.width)
            top, bottom = max(rows[0] - margin, 0), min(rows[-1] + margin, self.height)
        picture = continue_picture(self.image[top:bottom, left:right], small[top:bottom, left:right], self.unit, mirror)
        zoom = 2 if max(self.width, self.height) < 1300 else 1
        if zoom > 1:
            picture = cv2.resize(picture, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LANCZOS4)
        return Texture(picture, (left, top), zoom)

    def redraw_line(self, texture, polygon, cut):
        """Go on with the drawn outline of a shape where a nearer thing hid it."""
        points = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / self.unit)), endpoint=False)[:, None]
                            for a, b in zip(polygon, np.roll(polygon, -1, axis=0))])
        spots = ((points + cut.offset) * self.zoom).astype(int)
        spots = np.clip(spots, 0, [cut.mask.shape[1] - 1, cut.mask.shape[0] - 1])
        away = cv2.distanceTransform((~cut.mask).astype(np.uint8), cv2.DIST_L2, 5)[spots[:, 1], spots[:, 0]]
        lost = away > 1.5 * self.unit * self.zoom
        on_sheet = ((points > 0) & (points < [self.width, self.height])).all(axis=1)
        if not lost.any():
            return
        if lost.mean() > 0.8:  # hardly anything to measure: the usual line of the drawing
            inked = self.away > 0.6 * np.percentile(self.away, 99.8)
            borders, _ = cv2.findContours(inked.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            thick = max(1.0, 2.0 * inked.sum() / max(sum(len(b) for b in borders), 1))
            middle, colour = thick / 2, np.median(self.image[inked], axis=0)
        else:
            measured = self.measure_line(points, lost | ~on_sheet)
            if measured is None:
                return
            thick, middle, colour = measured
        centre = points.mean(axis=0)
        inward = (centre - points) / np.maximum(np.linalg.norm(centre - points, axis=1, keepdims=True), 1e-9)
        mark = np.zeros(texture.image.shape[:2], np.uint8)
        path = np.int32(((points + inward * middle - texture.corner) * texture.zoom - 0.5) * 16)
        near = np.convolve(np.r_[lost[-3:], lost, lost[:3]], np.ones(7), "valid") > 0  # overlap the visible ends
        for i in np.flatnonzero(near & np.roll(near, -1)):
            cv2.line(mark, tuple(path[i]), tuple(path[(i + 1) % len(path)]), 255, max(1, round(thick * texture.zoom)), cv2.LINE_AA, 4)
        mark = mark[..., None] / 255.0
        texture.image = np.ascontiguousarray((texture.image * (1 - mark) + colour * mark).astype(np.uint8))

    def measure_line(self, points, unusable):
        """(thickness, distance from the edge, colour) of a drawn outline."""
        centre = points.mean(axis=0)
        inward = (centre - points) / np.maximum(np.linalg.norm(centre - points, axis=1, keepdims=True), 1e-9)
        depths = np.arange(0, 9 * self.unit, 0.5)
        x, y = np.float32((points[~unusable][None] + inward[~unusable][None] * depths[:, None, None]).transpose(2, 0, 1))
        profile = np.median(cv2.remap(self.away, x, y, cv2.INTER_LINEAR), axis=1)
        if profile.max() < 15:
            return None
        inked = np.flatnonzero(profile > 0.5 * profile.max())
        best = int(profile.argmax())
        colours = cv2.remap(self.image, x[best][None], y[best][None], cv2.INTER_LINEAR)[0]
        return max(1.0, (inked[-1] - inked[0] + 1) * 0.5), depths[inked].mean(), np.median(colours, axis=0)

    def redrawn(self, mask):
        """Flat colours with clean edges; hidden places take what is around."""
        return Texture(self.palette[self.labels[nearest_index(mask)]], (0, 0), self.zoom)

    def beside(self, texture, strength):
        """Wall colours read from the picture right next to the outline."""
        soft = cv2.GaussianBlur(texture.image, (0, 0), 3 * self.unit * texture.zoom)
        return Beside(soft, texture.corner, texture.zoom, strength)

    def take(self, mask):
        """Mark a shape as used: the next layers are behind it."""
        if self.style == "paper":  # paint spreads past the edge, ink does not
            number = min(int(self.solid.max()) + 1, 255)
            self.solid[mask & (self.solid == 0)] = number
            mask = grow(mask, (1.6 if self.pale(mask) else 3.5) * self.unit * self.zoom)
            self.rims[mask & (self.rims == 0)] = number
        self.taken |= mask


class Beside:
    def __init__(self, image, corner, zoom, strength):
        self.image, self.corner, self.zoom, self.strength = image, corner, zoom, strength

    def __call__(self, points):
        x, y = np.float32((points - self.corner) * self.zoom).T
        return cv2.remap(self.image, x[None], y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0] * self.strength


def stem_runs(mask, side, reach):
    """Where lines leave the sheet: (start, end, sideways step per row)."""
    rows = mask if side else mask[::-1]
    reach = min(reach, len(rows) - 1)

    def runs(row):
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
        return list(zip(edges[::2], edges[1::2]))

    result = []
    for start, end in runs(rows[-1]):
        middle = first = (start + end) / 2
        for back in range(2, reach + 1):  # follow the line inwards
            near = [r for r in runs(rows[-back]) if r[0] < middle + end - start and r[1] > middle - end + start]
            if not near:
                break
            middle = min(((a + b) / 2 for a, b in near), key=lambda m: abs(m - middle))
        slope = (first - middle) / max(back - 1, 1)
        result.append((int(start), int(end), slope if abs(slope) > 0.02 else 0.0))
    return result


def paper_colour(image):
    """The colour of the empty sheet: the most common light colour."""
    bins = image.astype(int) // 8
    keys = bins @ np.array([1024, 32, 1])
    light = image.mean(axis=2)
    values, counts = np.unique(keys, return_counts=True)
    score = {}
    for value, count in zip(values, counts):
        score[value] = count
    best = max(score, key=lambda k: score[k] * (0.3 + (k // 1024 + k // 32 % 32 + k % 32) / 93))
    return np.median(image[(keys == best) & (light > 0)], axis=0).astype(np.uint8)


def disc(radius):
    side = 2 * max(1, int(round(radius))) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))


def grow(mask, radius):
    far = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    return far <= radius


def shrink(mask, radius):
    far = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return far > radius
