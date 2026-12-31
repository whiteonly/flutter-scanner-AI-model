"""Reads the two overlapping QR codes from a photo of a printed label.

Real printer inks don't separate cleanly into the red and blue channels, so
instead of reading one channel at a time:
  1. find the three green corner squares (green = both inks, on every label);
     with several labels in the photo, take the one nearest the middle
  2. straighten the label, using the small alignment squares too
  3. measure the colour of every QR square and sort them into four groups:
     paper, cyan, orange, green (cyan on orange)
     (a black label has one code: only paper and black)
  4. decode both codes, telling the decoder which squares the logo and the
     anti-copy pattern hide (see qrdecode.py)
"""
from itertools import permutations
import cv2
import numpy as np
from qrcode.util import pattern_position
import label, qrdecode

PX = 10                                    # pixels per QR square once straightened


def _both_inks(img):
    """Image that is dark only where both inks are printed (the green parts)."""
    b, r = [c.astype(np.float32) for c in (img[..., 0], img[..., 2])]
    paper = lambda c: cv2.resize(cv2.GaussianBlur(cv2.dilate(
        cv2.resize(c, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA),
        np.ones((9, 9))), (0, 0), 6), (c.shape[1], c.shape[0])) + 1
    return np.clip(255 * np.maximum(b / paper(b), r / paper(r)), 0, 255).astype(np.uint8)


def _corner_squares(dark):
    """Centres and square size of every QR corner square: ring, gap, dot."""
    out = []
    size = max(31, int(max(dark.shape) / 20) | 1)
    for bw in (cv2.adaptiveThreshold(dark, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV, size, 12),
               cv2.threshold(dark, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]):
        cs, tree = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for i, c in enumerate(cs):
            gap = tree[0][i][2]
            if gap < 0 or cv2.contourArea(c) < 150:
                continue
            gaps = []                      # the largest hole and the largest dot in it
            while gap >= 0:
                gaps.append(gap); gap = tree[0][gap][0]
            gap = max(gaps, key=lambda k: cv2.contourArea(cs[k]))
            dot, dots = tree[0][gap][2], []
            while dot >= 0:
                dots.append(dot); dot = tree[0][dot][0]
            if not dots:
                continue
            dot = max(dots, key=lambda k: cv2.contourArea(cs[k]))
            ring, hole, core = [cv2.contourArea(cs[k]) for k in (i, gap, dot)]
            (cx, cy), (w, h), _ = cv2.minAreaRect(c)
            if not (0.3 < hole / ring < 0.75 and 0.08 < core / ring < 0.35
                    and min(w, h) > 0.7 * max(w, h) and ring > 0.75 * w * h):
                continue
            (dx, dy), _, _ = cv2.minAreaRect(cs[dot])
            unit = np.sqrt(ring / 49)
            if np.hypot(cx - dx, cy - dy) < unit and all(
                    np.hypot(cx - o[0], cy - o[1]) > 3 * unit for o in out):
                out.append((cx, cy, unit))
    return out


def _labels(squares, shape):
    """Groups of three corner squares that form a label, nearest the middle first.
    Yields (top-left, top-right, bottom-left, square size)."""
    found = []
    for a, b, c in permutations(squares, 3):
        P, R, B = [np.array(v[:2]) for v in (a, b, c)]
        u = np.mean([a[2], b[2], c[2]])
        if max(a[2], b[2], c[2]) > 1.35 * min(a[2], b[2], c[2]):
            continue
        x, y = R - P, B - P
        lx, ly = np.linalg.norm(x), np.linalg.norm(y)
        cross = x[0] * y[1] - x[1] * y[0]
        if cross <= 0 or abs(x @ y) > 0.3 * lx * ly or not 0.75 < lx / ly < 1.33:
            continue
        if not 28 < (lx + ly) / 2 / u < 90:
            continue
        mid = (R + B) / 2 - np.array([shape[1], shape[0]]) / 2
        found.append((np.linalg.norm(mid), (P, R, B, u)))
    return [f[1] for f in sorted(found, key=lambda f: f[0])]


def _straighten(dark, corners, mods, version):
    """Transform from QR squares to photo pixels."""
    P, R, B = corners
    src = [(3.5, 3.5), (mods - 3.5, 3.5), (3.5, mods - 3.5)]
    dst = [P, R, B]
    H = np.vstack([cv2.getAffineTransform(np.float32(src), np.float32(dst)), [0, 0, 1]])
    mark = np.full((7, 7), 255, np.uint8)  # alignment square with its surroundings
    mark[1:6, 1:6] = 0; mark[2:5, 2:5] = 255; mark[3, 3] = 0
    mark = cv2.GaussianBlur(cv2.resize(mark[1:6, 1:6], None, fx=PX, fy=PX, interpolation=cv2.INTER_NEAREST), (0, 0), 2)

    def find(cx, cy, H, reach):
        n = int((5 + 2 * reach) * PX)
        T = np.array([[1 / PX, 0, cx - n / 2 / PX], [0, 1 / PX, cy - n / 2 / PX], [0, 0, 1]])
        view = cv2.warpPerspective(dark, H @ T, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderValue=255)
        _, v, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(view, mark, cv2.TM_CCOEFF_NORMED))
        if v < 0.6:
            return None
        q = H @ T @ np.array([mx + 2.5 * PX, my + 2.5 * PX, 1])
        return q[:2] / q[2]

    pos = pattern_position(version)
    spots = [(x + .5, y + .5) for x in pos for y in pos]
    ends = {(pos[0], pos[0]), (pos[0], pos[-1]), (pos[-1], pos[0])}
    spots = [s for s in spots if (int(s[0]), int(s[1])) not in ends]
    # The far corner first: it fixes the perspective, the others then fall close by.
    far = (pos[-1] + .5, pos[-1] + .5)
    q = find(*far, H, 4)
    if q is not None:
        H = cv2.getPerspectiveTransform(np.float32(src + [far]), np.float32(dst + [q]))
        src, dst = src + [far], dst + [q]
    for s in spots:
        if s == far:
            continue
        q = find(*s, H, 1.5)
        if q is not None:
            src, dst = src + [s], dst + [q]
    if len(src) >= 5 and far in src:
        better, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC,
                                       0.7 * np.linalg.norm(R - P) / mods)
        if better is not None:
            H = better
    return H


def _covered(mods):
    """Squares hidden by the logo and the anti-copy pattern."""
    m = np.zeros((mods, mods), bool)
    a = (mods - label.LOGO_HOLE) // 2
    m[a:a + label.LOGO_HOLE, a:a + label.LOGO_HOLE] = True
    a = (mods - label.HOLE) // 2
    m[a:a + label.HOLE, mods - label.HOLE:] = True
    return m


def _layers(img, H, mods):
    """Sort every QR square by colour; returns the two codes
    (True = ink) and how unsure we are of every square in each."""
    edge = 3                               # include some white border as 'paper'
    n = (mods + 2 * edge) * PX
    T = np.array([[1 / PX, 0, -edge], [0, 1 / PX, -edge], [0, 0, 1]])
    unit = np.linalg.norm((H @ [mods, 0, 1])[:2] / (H @ [mods, 0, 1])[2] - (H @ [0, 0, 1])[:2] / H[2, 2]) / mods
    if unit > 2 * PX:                      # avoid aliasing when shrinking
        img = cv2.blur(img, (int(unit / PX),) * 2)
    flat = cv2.warpPerspective(img, H @ T, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE).astype(np.float32) + 1
    k = PX // 5                            # use only the middle of each square
    cells = flat.reshape(mods + 2 * edge, PX, mods + 2 * edge, PX, 3)[:, k:-k, :, k:-k].mean((1, 3))
    # Ink amount = how much darker than the paper around it (evens out lighting).
    paper = np.dstack([cv2.GaussianBlur(cv2.dilate(cells[..., c], np.ones((9, 9))), (0, 0), 4) for c in range(3)])
    ink = np.maximum(0, -np.log(np.minimum(cells / paper, 1)))[edge:-edge, edge:-edge]

    hidden = _covered(mods)
    px = ink[~hidden]
    green = np.median(np.concatenate([ink[0, :7], ink[6, :7], ink[0, -7:], ink[-1, :7]]), 0)
    # Start from ideal inks, then let the photo's own colours correct them.
    centres = np.array([[0, 0, 0], green * [.2, .5, 1], green * [1, .5, .25], green], np.float32)
    for _ in range(12):
        near = ((px[:, None] - centres) ** 2).sum(2).argmin(1)
        new = np.array([np.median(px[near == i], 0) if (near == i).sum() > 10 else centres[i] for i in range(4)])
        if np.allclose(new, centres, atol=1e-3):
            break
        centres = new
    far = ((ink[:, :, None] - centres) ** 2).sum(3)
    group = far.argmin(2)
    A, B = (group == 1) | (group == 3), (group == 2) | (group == 3)
    # Unsure = the best group with this ink fits hardly better than the best without.
    near = lambda i, j: np.sqrt(np.minimum(far[..., i], far[..., j]))
    unsure = lambda w, wo: -np.abs(w - wo) / (w + wo + 1e-6)
    # The same squares read as one black code: dark or not, whatever the colour.
    level = ink.mean(2) / max(float(green.mean()), 1e-6)
    seen = level[~hidden]
    lo, hi = [float(np.median(v)) if len(v) else d for v, d in ((seen[seen < .5], 0), (seen[seen >= .5], 1))]
    dark = np.abs(level - lo), np.abs(level - hi)
    return (A, B, unsure(near(1, 3), near(0, 2)), unsure(near(2, 3), near(0, 1)),
            dark[1] < dark[0], unsure(*dark))


def _timing(dark, H, mods):
    """How well the alternating squares along the top and left edges are there.
    Near 1 for a real label; near 0 if the corners belong to different labels."""
    k = np.arange(8, mods - 8)
    want = np.where(k % 2, 1.0, -1.0)
    out = []
    for x, y in ((k + .5, np.full(len(k), 6.5)), (np.full(len(k), 6.5), k + .5)):
        q = H @ np.vstack([x, y, np.ones(len(k))])
        q = (q[:2] / q[2]).astype(np.float32)
        v = cv2.remap(dark, q[0][None], q[1][None], cv2.INTER_LINEAR, borderValue=255)[0].astype(float)
        out.append(0 if v.std() < 3 else np.corrcoef(v, want)[0, 1])
    return min(out)


def read(img):
    """Returns (textA, textB, corners, box). Texts are "" if unreadable; box is
    the area around the chosen label, or None if no label was found. A label
    with one black QR gives the same text twice."""
    big = max(img.shape)
    for size in (2000, 1200, 3200):
        k = min(1.0, size / big)
        small = img if k == 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        dark = _both_inks(small)
        for P, R, B, unit in _labels(_corner_squares(dark), small.shape)[:20]:
            guess = ((np.linalg.norm(R - P) + np.linalg.norm(B - P)) / 2 / unit + 7 - 17) / 4
            tries = []
            for version in range(label.SMALL_VERSION, label.MIN_VERSION + 3):
                if abs(version - guess) < 2.5:
                    mods = 17 + 4 * version
                    H = _straighten(dark, (P, R, B), mods, version)
                    tries.append((_timing(dark, H, mods), mods, H))
            if not tries:
                continue
            fit, mods, H = max(tries, key=lambda v: v[0])
            if fit < 0.5:
                continue                   # corners of two different labels
            # This is the label nearest the middle. Whatever happens now, never
            # answer for a neighbour instead.
            corners = np.float32([P, R, R + B - P, B])
            reach = 0.45 * np.linalg.norm(R - P)
            box = (*np.maximum(0, (corners.min(0) - reach) / k).astype(int),
                   *((corners.max(0) + reach) / k).astype(int))
            full = np.diag([1 / k, 1 / k, 1]) @ H
            inkA, inkB, unsureA, unsureB, inkK, unsureK = _layers(img, full, mods)
            hidden = _covered(mods)
            a, b = qrdecode.decode(inkA, hidden, unsureA), qrdecode.decode(inkB, hidden, unsureB)
            if not (a and b):              # two colour layers read as one give nothing
                k1 = qrdecode.decode(inkK, hidden, unsureK)
                a, b = (k1, k1) if k1 else (a, b)
            sq = np.float32([[[0, 0], [mods, 0], [mods, mods], [0, mods]]])
            return a, b, cv2.perspectiveTransform(sq, full)[0].astype(np.float32), box
        if k == 1:
            break
    return "", "", None, None
