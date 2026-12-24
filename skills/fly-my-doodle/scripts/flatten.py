"""Photo of a sheet, a whiteboard or a page -> a straight, evenly lit picture.

    python3 flatten.py photo.jpg sheet.png
    python3 flatten.py photo.jpg sheet.png --corners 236,218 1620,118 1716,1130 120,1188
    python3 flatten.py scan.jpg sheet.png --whole        only even out the light

The corners are found by themselves if the sheet stands out from what it lies
on; otherwise read them off a grid made with look.py. Order does not matter.
Only the light is corrected: the colours of the drawing are not repainted.
"""
import argparse
import pathlib

import cv2
import numpy as np

from drawing import load_image, to_lab


def find_corners(image):
    """The four corners of the largest bright quadrilateral, or None."""
    scale = 700 / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = to_lab(cv2.bilateralFilter(small, 7, 40, 7))
    level = np.uint8(np.clip(lab[..., 0] * 2.55, 0, 255))
    best, best_area = None, 0.12 * level.size
    bright, _ = cv2.threshold(level, 0, 255, cv2.THRESH_OTSU)
    for limit in (bright, bright * 1.12, bright * 0.88):
        mask = cv2.morphologyEx((level > limit).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            hull = cv2.convexHull(contour)
            area = cv2.contourArea(hull)
            if area < best_area or cv2.contourArea(contour) < 0.8 * area:
                continue
            for share in np.arange(0.01, 0.07, 0.005):
                corners = cv2.approxPolyDP(hull, share * cv2.arcLength(hull, True), True)[:, 0]
                if len(corners) == 4:
                    best, best_area = sharp_corners(contour[:, 0], corners), area
                    break
    if best is None or cv2.contourArea(np.float32(best)) > 0.985 * level.size:
        return None
    return (best + 0.5) / scale


def sharp_corners(border, corners):
    """Corners as the crossings of the four sides: exact even if one is bent."""
    lines = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        way = (b - a) / np.linalg.norm(b - a)
        along = (border - a) @ way / np.linalg.norm(b - a)
        off = np.abs((border - a) @ np.array([-way[1], way[0]]))
        near = border[(along > 0.08) & (along < 0.92) & (off < 9)]
        dx, dy, x, y = cv2.fitLine(np.float32(near), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x, y]), np.array([dx, dy])))
    result = []
    for (p, u), (q, v) in zip(lines[-1:] + lines[:-1], lines):
        s = np.linalg.solve(np.column_stack([u, -v]), q - p)[0]
        result.append(p + u * s)
    return np.float64(result)


def in_order(corners):
    """Top left, top right, bottom right, bottom left."""
    c = np.float64(corners)
    middle = c.mean(axis=0)
    c = c[np.argsort(np.arctan2(c[:, 1] - middle[1], c[:, 0] - middle[0]))]
    return np.roll(c, -int(c.sum(axis=1).argmin()), axis=0)


def true_ratio(corners, size):
    """Width / height of the real sheet, worked out from the perspective."""
    a, b, d, c = corners[0], corners[1], corners[2], corners[3]
    centre = np.array(size) / 2.0
    m1, m2, m3, m4 = (np.append(p - centre, 1.0) for p in (a, b, c, d))
    k2 = np.cross(m1, m4) @ m3 / (np.cross(m2, m4) @ m3)
    k3 = np.cross(m1, m4) @ m2 / (np.cross(m3, m4) @ m2)
    n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    plain = (np.linalg.norm(b - a) + np.linalg.norm(d - c)) / (np.linalg.norm(c - a) + np.linalg.norm(d - b))
    if abs(n2[2]) < 1e-4 or abs(n3[2]) < 1e-4:
        return plain  # photographed straight from the front
    focus = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
    if focus <= 0:
        return plain
    squash = np.array([1 / focus, 1 / focus, 1.0])
    ratio = np.sqrt((n2 ** 2 @ squash) / (n3 ** 2 @ squash))
    return ratio if 0.6 < ratio / plain < 1.7 else plain


def even_light(image, white=248.0):
    """Divide by the light that falls on the bare paper (a smooth surface)."""
    height, width = image.shape[:2]
    scale = 240 / max(height, width)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float64) + 1
    rows, columns = np.mgrid[0:small.shape[0], 0:small.shape[1]]
    terms = surface(columns / small.shape[1], rows / small.shape[0])
    level = np.log(small).mean(axis=2)
    near = cv2.dilate(level, np.ones((31, 31), np.uint8))
    paper = level > near - 0.06  # the lightest spots of every neighbourhood
    for _ in range(8):
        fit = np.linalg.lstsq(terms[paper], level[paper], rcond=None)[0]
        rest = level - terms @ fit
        paper = np.abs(rest - np.median(rest[paper])) < 0.045
        if paper.mean() < 0.04:
            print("too little bare paper to measure the light, it stays as it is")
            return image
    y, x = np.mgrid[0:height, 0:width]
    terms_full = surface((x + 0.5) / width, (y + 0.5) / height)
    result = np.empty(image.shape, np.float32)
    for c in range(3):  # each channel on its own: this takes the colour cast away as well
        fit = np.linalg.lstsq(terms[paper], np.log(small[..., c])[paper], rcond=None)[0]
        result[..., c] = (image[..., c] + 1.0) / np.exp(terms_full @ fit) * white
    return np.clip(result, 0, 255).astype(np.uint8)


def surface(x, y):
    return np.stack([np.ones_like(x), x, y, x * y, x ** 2, y ** 2, x ** 2 * y, x * y ** 2, x ** 3, y ** 3], axis=-1)


def flatten(image, corners=None, ratio=None, trim=0.004):
    """The sheet inside the four corners, seen from the front."""
    corners = in_order(corners)
    ratio = ratio or true_ratio(corners, image.shape[1::-1])
    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    width = max(sides[0], sides[2])
    width, height = (width, width / ratio) if width / ratio >= max(sides[1], sides[3]) * 0.98 else (max(sides[1], sides[3]) * ratio, max(sides[1], sides[3]))
    width, height = int(round(width)), int(round(height))
    edge = trim * max(width, height)  # a hair inside, so that no table shows
    target = np.float32([(-edge, -edge), (width + edge, -edge), (width + edge, height + edge), (-edge, height + edge)])
    turn = cv2.getPerspectiveTransform(np.float32(corners), target)
    return cv2.warpPerspective(image, turn, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", type=pathlib.Path)
    parser.add_argument("sheet", type=pathlib.Path)
    parser.add_argument("--corners", nargs=4, metavar="X,Y", help="the four corners in pixels of the photo")
    parser.add_argument("--ratio", type=float, help="width / height of the real sheet, if known (A4 upright: 0.707)")
    parser.add_argument("--whole", action="store_true", help="keep the frame as it is, only even out the light")
    parser.add_argument("--keep-light", action="store_true", help="do not touch the light")
    options = parser.parse_args()
    image = load_image(options.photo)
    if not options.whole:
        if options.corners:
            corners = np.array([[float(v) for v in point.split(",")] for point in options.corners])
        else:
            corners = find_corners(image)
            if corners is None:
                raise SystemExit("The corners of the sheet cannot be told from the background. Look at the photo with look.py "
                                 "and pass --corners, or --whole if the sheet fills the frame.")
        corners = in_order(corners)
        print("corners:", " ".join(f"{x:.0f},{y:.0f}" for x, y in corners))
        image = flatten(image, corners, options.ratio)
    if not options.keep_light:
        image = even_light(image)
    cv2.imwrite(str(options.sheet), image[..., ::-1])
    print(f"{options.sheet}: {image.shape[1]} x {image.shape[0]}")


if __name__ == "__main__":
    main()
