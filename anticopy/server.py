"""Verification server. The phone opens /scan (offline.html) and photographs the
label. The page sends the photo here; if the server can't be reached the page
checks the signature itself. On a black label the server checks the signature;
on a colour label it splits the two layers, decrypts the serial (layer A) and
checks the signature (layer B). Then it checks how sharply the secret pattern
and the serial text were printed.

Run:  python server.py     (phone and PC on the same Wi-Fi)
"""
import os, re
from datetime import date
import cv2
import numpy as np
from functools import lru_cache
from flask import Flask, Response, jsonify, render_template_string, request
import db, keys, label, reader, serial_ai, text_ai

THRESHOLD = 0.73     # from simulated 3 cm prints; CALIBRATE with real genuine vs copied labels
TEXT_AI_MIN = 0.3    # AI: below this the serial text looks photocopied/reprinted
TEXT_AI_ENFORCE = False  # shown only; set True once trained and tested on real prints and copies
SERIAL_AI_ENFORCE = False  # FasterViT serial reader: log only until tested on real printed labels
ACCEPT_OLD_DESIGNS = False  # serials 1-143 (code inside the QR, no link) are retired; True accepts them again
SCAN_ALERT = 20      # flag a code scanned more than this many times

app = Flask(__name__)

def locate_qr(img):
    """Find the QR corners. Phone photos are huge, and OpenCV's detector often
    misses QR codes in them, so try several downscaled copies too."""
    det = cv2.QRCodeDetector()
    big = max(img.shape)
    found = None
    # Try the photo at several sizes: OpenCV's detector is picky about scale.
    scales = sorted({min(1.0, t / big) for t in (2000, 1400, 1000, 800, 600)}
                    | ({1.0} if big <= 2500 else set())
                    | {k for k in (0.75, 0.5) if k * big >= 400}, reverse=True)
    for k in scales:
        small = img if k == 1.0 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        for im in (small, cv2.equalizeHist(small)):
            data, pts, _ = det.detectAndDecode(im)
            if pts is not None and data:
                return pts.reshape(4, 2).astype(np.float32) / k, data
            if found is None:
                ok, pts = det.detect(im)
                if ok and pts is not None:
                    found = pts.reshape(4, 2).astype(np.float32) / k
    return found, ""


def split_layers(img_bgr):
    """Cyan ink (layer A) absorbs red light, yellow ink (layer B) absorbs blue
    light, so the red and blue channels each hold one QR code."""
    stretch = lambda c: cv2.normalize(c, None, 0, 255, cv2.NORM_MINMAX)
    return stretch(img_bgr[..., 2]), stretch(img_bgr[..., 0])


def read_channels(img_bgr):
    """Older, simpler reading, one colour channel per layer. Kept as a second
    try. Returns (textA, textB, corners)."""
    chA, chB = split_layers(img_bgr)
    ptsA, textA = locate_qr(chA)
    if ptsA is None or not textA:
        return "", "", ptsA
    _, textB = locate_qr(chB)
    if not textB:                                 # both layers share corners: straighten and retry
        for n in (570, 855, 1140, 490, 735, 980):
            d = np.float32([[0, 0], [n, 0], [n, n], [0, n]]) + 60
            flat = cv2.warpPerspective(chB, cv2.getPerspectiveTransform(ptsA, d), (n + 120, n + 120),
                                       flags=cv2.INTER_AREA, borderValue=255)
            textB = locate_qr(flat)[1]
            if textB:
                break
    return textA, textB, ptsA


def find_link(img_bgr):
    """A label with a web link: (text, corners) of the QR nearest the middle."""
    det, big = cv2.QRCodeDetector(), max(img_bgr.shape)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mid = np.float32([gray.shape[1], gray.shape[0]]) / 2
    for t in (1400, 900, 2200, 600, 3200):
        k = min(1.0, t / big)
        small = gray if k == 1 else cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ok, texts, pts, _ = det.detectAndDecodeMulti(small)
        found = [(x, p / k) for x, p in zip(texts, pts) if x] if ok else []
        if not found:
            x, p, _ = det.detectAndDecode(small)
            found = [(x, p.reshape(4, 2) / k)] if x else []
        if found:
            return min(found, key=lambda f: np.linalg.norm(f[1].mean(0) - mid))
    return "", None


def decode(img_bgr):
    """Returns (fields dict, corner points, error)."""
    text, pts = find_link(img_bgr)
    if re.match(r"https?://", text, re.I):
        serial = keys.read_link_code(text.rsplit("/", 1)[1])
        # The whole link must be ours, so a copied code on someone else's site fails.
        if not serial or not db.issued(serial) or text.upper() != label.link(serial, db.url(serial)):
            return None, None, "INVALID link - not one of our labels"
        return {"serial": serial, "product": None, "batch": None, "expiry": None,
                "kid": keys.CURRENT_KID, "black": False, "link": True}, pts.astype(np.float32), None
    return decode_signed(img_bgr)


def decode_signed(img_bgr):
    """Retired designs (serials 1-143): signed code inside the QR."""
    textA, textB, pts, box = reader.read(img_bgr)
    if not (textA and textB):
        # Second try, but only on the label the reader chose, never a neighbour.
        x0, y0, x1, y1 = box or (0, 0, img_bgr.shape[1], img_bgr.shape[0])
        a, b, p = read_channels(img_bgr[y0:y1, x0:x1])
        if p is None and box is None:
            return None, None, "Code not found - hold the phone closer and steady, then retake"
        textA, textB = textA or a, textB or b
        if pts is None and p is not None:
            pts = p + np.float32([x0, y0])
    if not textA:
        return None, None, "Code seen but not readable - retake, sharper and closer"
    fieldsA, kidA = keys.verify_layer_b(textA)    # one black QR: only the signed code
    black = fieldsA is not None
    if black:
        textB = textA
    else:
        fieldsA, kidA = keys.decrypt_layer_a(textA)   # AES-GCM: fails if not made with our key
    if fieldsA is None:
        return None, None, "INVALID code - not one of our labels"
    if not textB:
        return None, None, "Second layer not readable - retake, sharper and with good light"
    fieldsB, kidB = keys.verify_layer_b(textB)    # Ed25519 signature
    if fieldsB is None:
        return None, None, "INVALID signature - not one of our labels"
    if fieldsA != fieldsB or kidA != kidB:        # both layers must describe the same item
        return None, None, "INVALID - the two layers do not match (tampered label)"
    info = keys.unpack(fieldsA)
    if not re.fullmatch(r"[A-Za-z0-9-]+", info["serial"]):
        return None, None, "INVALID serial"
    info["kid"], info["black"] = kidA, black
    return info, pts, None


@lru_cache(maxsize=64)
def reference(serial, product, batch, expiry, kid, black=False, font="consolas"):
    """Recreate the label exactly as it was printed (nothing is stored)."""
    out = label.build(serial, product, batch, expiry, kid, black, font)
    del out["image"]                              # large, and not needed for checking
    return out


@lru_cache(maxsize=64)
def link_reference(serial, url):
    out = label.build_link(serial, url)
    del out["image"]
    return out


def reference_for(info):
    """The reference of any label decode() returned."""
    s = info["serial"]
    if info.get("link"):
        return link_reference(s, db.url(s))
    return reference(s, info["product"], info["batch"], info["expiry"], info["kid"], info["black"], db.font(s))


def refine_corners(img_gray, ref, pts):
    """The QR reader often guesses the bottom-right corner a little wrong.
    Line the photo up with the known QR code (serial text not used) and return
    better corners; keeps the originals if that doesn't improve the match."""
    n = 456                                                      # working size
    known = cv2.GaussianBlur(ref["symbol"], (0, 0), 2)
    sq = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    back = cv2.getPerspectiveTransform(sq, np.float32(pts))      # known -> photo
    k = max(1, int(np.linalg.norm(pts[1] - pts[0]) / n))         # avoid aliasing
    smooth = cv2.blur(img_gray, (k, k))
    view = lambda B: cv2.GaussianBlur(cv2.warpPerspective(
        smooth, B, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), (0, 0), 2)
    match = lambda v: float(cv2.matchTemplate(v, known, cv2.TM_CCOEFF_NORMED)[0, 0])
    first = view(back)
    try:
        _, W = cv2.findTransformECC(known, first, np.eye(3, dtype=np.float32),
                                    cv2.MOTION_HOMOGRAPHY,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
    except cv2.error:
        return pts
    new = back @ W
    if match(view(new)) <= match(first):
        return pts
    return cv2.perspectiveTransform(sq[None], new)[0].astype(np.float32)


def score(img_gray, ref, pts):
    pattern, S, P = ref["pattern"], ref["S"], ref["P"]
    # pattern's top-left corner, measured from the QR symbol's top-left
    px, py = ref["px"], ref["py"]

    # Work at the photo's own resolution (never upsample beyond it).
    seen = np.linalg.norm(pts[1] - pts[0])
    f = min(1.0, seen / S)
    dst = np.float32([[0, 0], [S, 0], [S, S], [0, S]]) * f
    H = cv2.getPerspectiveTransform(pts, dst)
    m = int(0.06 * P * f)
    W, Hh = int((px + P) * f) + m + 1, int((py + P) * f) + m + 1
    warped = cv2.warpPerspective(img_gray, H, (W, Hh))

    # Cut pattern area with a margin so small corner errors are tolerated.
    x0, y0 = int(px * f), int(py * f)
    region = warped[max(0, y0 - m):y0 + int(P * f) + m, max(0, x0 - m):x0 + int(P * f) + m]

    ref = ((1 - pattern) * 255).astype(np.uint8)
    ref = cv2.resize(ref, (int(P * f), int(P * f)), interpolation=cv2.INTER_AREA)
    if region.shape[0] < ref.shape[0] or region.shape[1] < ref.shape[1]:
        return None, "Label partly outside the photo - retake"
    # 1) coarse: find where the whole pattern sits (blurred, tolerant)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 3)
    _, _, _, (ox, oy) = cv2.minMaxLoc(cv2.matchTemplate(blur(region), blur(ref), cv2.TM_CCOEFF_NORMED))
    # 2) fine: 4x4 tiles, each re-aligned within a few px, sharp correlation.
    #    Copies lose fine detail, so their sharp correlation drops.
    T, r, scores = 4, max(5, int(0.03 * P * f)), []
    th, tw = ref.shape[0] // T, ref.shape[1] // T
    for i in range(T):
        for j in range(T):
            y, x = oy + i * th, ox + j * tw
            win = region[max(0, y - r):y + th + r, max(0, x - r):x + tw + r]
            tile = ref[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            if win.shape[0] >= th and win.shape[1] >= tw:
                scores.append(cv2.matchTemplate(win, tile, cv2.TM_CCOEFF_NORMED).max())
    return float(np.median(scores)), None


TEXT_SIZE_TOL = 0.08    # printed serial height/width may differ by at most 8%
TEXT_POS_TOL = 1.0      # ... and sit at most 1 QR module away from where it belongs
TEXT_SHAPE_MIN = 0.60   # whole-serial shape match (CALIBRATE)
TEXT_CHAR_MIN = 0.45    # weakest single character match (CALIBRATE)


GLYPHS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
_glyph_cache = {}


def _glyphs(font_path, px, f):
    """Every possible serial character, drawn in our font and scaled like the photo."""
    key = (font_path, px, round(f, 3))
    if key not in _glyph_cache:
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype(font_path, px)
        except OSError:
            font = ImageFont.load_default(size=px)
        out = {}
        for ch in GLYPHS:
            im = Image.new("L", (px * 2, px * 2), 255)
            d = ImageDraw.Draw(im)
            d.text((px // 2, px // 4), ch, fill=0, font=font)
            l, t, r, b = d.textbbox((px // 2, px // 4), ch, font=font)
            g = np.array(im.crop((l - 1, t - 1, r + 1, b + 1)))
            g = cv2.resize(g, (max(3, int(g.shape[1] * f)), max(3, int(g.shape[0] * f))),
                           interpolation=cv2.INTER_AREA)
            if g.std() > 1:
                out[ch] = g
        _glyph_cache[key] = out
    return _glyph_cache[key]


def _ink_box(gray, drop_edges=False, min_h=0):
    """Bounding box of the dark text, ignoring specks and marks shorter than
    min_h (and, if asked, marks cut off by the window edge, such as the QR's
    own border)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    h, w = gray.shape
    edge = lambda s: s[0] == 0 or s[1] == 0 or s[0] + s[2] >= w or s[1] + s[3] >= h
    keep = [s for s in stats[1:] if s[cv2.CC_STAT_AREA] > 0.0005 * gray.size
            and s[cv2.CC_STAT_HEIGHT] >= min_h
            and not (drop_edges and edge(s))]
    if not keep:
        return None
    # Width from the outermost letters; height and vertical position from the
    # median letter, so a slightly tilted photo doesn't look like bigger text.
    x0 = min(s[0] for s in keep); x1 = max(s[0] + s[2] for s in keep)
    tall = [s for s in keep if s[3] >= 0.6 * max(k[3] for k in keep)]
    hh = float(np.median([s[3] for s in tall]))
    yc = float(np.median([s[1] + s[3] / 2 for s in tall]))
    return x0, yc - hh / 2, x1 - x0, hh


def text_check(img_gray, ref_label, serial, pts):
    """Compare the printed serial with the exact text we printed: size,
    position, overall letter shapes and every single character."""
    t, S, box = ref_label["text"], ref_label["S"], ref_label["box"]
    # 60 px high text is plenty for this check; larger only makes it slow.
    f = min(1.0, 60 / t["px"], np.linalg.norm(pts[1] - pts[0]) / S)
    M = int(0.4 * t["px"] * f)                    # search margin around the strip
    # Map the QR corners so that the serial strip lands at (M, M).
    off = np.float32([t["strip_x"], t["strip_y"]]) * f - M
    dst = np.float32([[0, 0], [S, 0], [S, S], [0, S]]) * f - off
    H = cv2.getPerspectiveTransform(pts, dst)
    w, h = int(t["strip_w"] * f) + 2 * M, int(t["strip_h"] * f) + 2 * M
    photo = cv2.warpPerspective(img_gray, H, (w, h), borderValue=0)
    outside = cv2.warpPerspective(np.full_like(img_gray, 255), H, (w, h), borderValue=0)
    # The characters themselves must be inside the photo (margins may be cut off).
    cx0 = min(c[0] for c in t["chars"]); cx1 = max(c[2] for c in t["chars"])
    cy0 = min(c[1] for c in t["chars"]); cy1 = max(c[3] for c in t["chars"])
    core = outside[int(cy0 * f) + M:int(cy1 * f) + M, int(cx0 * f) + M:int(cx1 * f) + M]
    photo[outside == 0] = 255                     # treat cut-off margin as blank paper
    if core.size == 0 or (core == 0).mean() > 0.01:
        return {"ok": False, "missing": True,
                "why": "Serial number not fully in the photo - retake including the number"}

    ref = cv2.resize(t["strip"], (int(t["strip_w"] * f), int(t["strip_h"] * f)), interpolation=cv2.INTER_AREA)
    ref = cv2.copyMakeBorder(ref, M, M, M, M, cv2.BORDER_CONSTANT, value=255)

    mod = box * f
    rb = _ink_box(ref)
    rbi = [int(round(v)) for v in rb]           # integer copy for cropping
    # Curved paper or slightly wrong QR corners tilt the text by a few degrees.
    # Try small tilts around the text's centre and keep the best match.
    pad = max(2, int(0.15 * t["px"] * f))
    tmpl = ref[rbi[1] - pad:rbi[1] + rbi[3] + pad, rbi[0] - pad:rbi[0] + rbi[2] + pad]
    xc, best, flat = rb[0] + rb[2] / 2, -1.0, photo
    for k in np.linspace(-0.08, 0.08, 17):
        A = np.float32([[1, 0, 0], [k, 1, -k * xc]])
        p = cv2.warpAffine(photo, A, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        v = cv2.minMaxLoc(cv2.matchTemplate(p, tmpl, cv2.TM_CCOEFF_NORMED))[1]
        if v > best:
            best, flat = v, p
    photo = flat
    # Only look for the printed text near where it belongs, so the QR's own
    # bottom edge or other print never counts as part of the serial.
    ex = int(max(2 * mod, 0.2 * rb[3]))
    wx0, wy0 = max(0, rbi[0] - ex), max(0, rbi[1] - ex)
    win = photo[wy0:rbi[1] + rbi[3] + ex, wx0:rbi[0] + rbi[2] + ex]
    pb = _ink_box(win, drop_edges=True, min_h=0.4 * rb[3])
    if pb is None:
        return {"ok": False, "why": "No serial number printed"}
    pb = (pb[0] + wx0, pb[1] + wy0, pb[2], pb[3])
    size_h, size_w = pb[3] / rb[3], pb[2] / rb[2]
    dx, dy = (pb[0] - rb[0]) / mod, (pb[1] - rb[1]) / mod

    # Overall shape: slide the reference text over the photo (small search).
    tx, ty, tw, th = rbi
    res = cv2.matchTemplate(photo, tmpl, cv2.TM_CCOEFF_NORMED)
    _, shape, _, (mx, my) = cv2.minMaxLoc(res)
    sx, sy = mx - (tx - pad), my - (ty - pad)    # shift photo vs reference

    # Every character on its own: each printed character is compared with every
    # possible character in our font, and the expected one must win clearly.
    # Catches one swapped digit or letter.
    glyphs = _glyphs(t["font"], t["px"], f)
    pad_c = max(3, int(0.2 * t["px"] * f))
    worst, worst_i, wrong = 1.0, -1, None
    for i, (l, tp, r, b) in enumerate(t["chars"]):
        if serial[i] not in glyphs:
            continue
        l, tp, r, b = [int(v * f) + M for v in (l, tp, r, b)]
        y0c, x0c = max(0, tp + sy - pad_c), max(0, l + sx - pad_c)
        win = photo[y0c:b + sy + pad_c, x0c:r + sx + pad_c]
        scores = {}
        for ch, g in glyphs.items():
            if win.shape[0] >= g.shape[0] and win.shape[1] >= g.shape[1]:
                scores[ch] = float(cv2.matchTemplate(win, g, cv2.TM_CCOEFF_NORMED).max())
        mine = scores.get(serial[i], 0.0)
        if t["font_name"] == "tiki":              # its 0 and O look the same: a digit's rivals are digits
            scores = {k: v for k, v in scores.items() if k.isdigit() == serial[i].isdigit()}
        rival = max((v for k, v in scores.items() if k != serial[i]), default=0.0)
        if mine < worst:
            worst, worst_i = mine, i
        if mine - rival < 0.02 and wrong is None:
            best = max(scores, key=scores.get)
            wrong = (i, best, mine, scores[best])

    why = []
    if abs(size_h - 1) > TEXT_SIZE_TOL or abs(size_w - 1) > TEXT_SIZE_TOL:
        why.append(f"wrong size ({size_h:.0%} high, {size_w:.0%} wide)")
    if abs(dx) > TEXT_POS_TOL or abs(dy) > TEXT_POS_TOL:
        why.append(f"wrong position ({dx:+.1f}, {dy:+.1f} modules)")
    if shape < TEXT_SHAPE_MIN:
        why.append(f"font does not match (shape {shape:.2f})")
    elif wrong:
        i, best, mine, other = wrong
        why.append(f"character {i + 1} should be '{serial[i]}' but looks like '{best}'")
    elif worst < TEXT_CHAR_MIN:
        why.append(f"character {worst_i + 1} ('{serial[worst_i]}') does not match ({worst:.2f})")
    return {"ok": not why, "why": "; ".join(why) or "font, size and position match",
            "size_h": size_h, "size_w": size_w, "dx": dx, "dy": dy,
            "shape": shape, "worst_char": worst}


def answer(result, message, **more):
    """JSON for the page. result: GENUINE, SUSPICIOUS, FAKE, RECALLED or RETAKE."""
    return jsonify(result=result, message=message, **more)


@app.after_request
def allow_saved_page(resp):
    # The page saved on a phone has no web address of its own, so it may only
    # read our answers if we allow any origin. There are no logins or cookies.
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


def page():
    return open("offline.html", encoding="utf-8").read().replace("__SERVER__", request.host_url.rstrip("/"))


@app.get("/")
@app.get("/scan")
@app.get("/offline")
def scan_page():
    return page()


@app.get("/save")
def save_page():
    """The same page as a file, to keep on the phone for offline use."""
    return Response(page(), mimetype="text/html",
                    headers={"Content-Disposition": "attachment; filename=MAA-check.html"})


@app.get("/ping")
def ping():
    return "ok"


@app.post("/check")
def check():
    photo = request.files.get("photo")
    raw = photo.read() if photo else b""
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if img is None:
        return answer("RETAKE", "No readable photo received")
    os.makedirs("uploads", exist_ok=True)                 # keep photos for tuning
    n = len(os.listdir("uploads"))
    cv2.imwrite(f"uploads/{n:04d}.jpg", img)

    info, pts, err = decode(img)
    code_id = info["serial"] if info else None
    if not err and not db.issued(code_id):
        err = "INVALID - serial number was never issued"
    if not err and bool(info.get("link")) != (db.ink(code_id) == "link"):
        err = "INVALID - this serial was not printed with this kind of QR"
    if not err and not ACCEPT_OLD_DESIGNS and not info.get("link"):
        print(f"upload {n:04d} {code_id} -> old design, retired")
        return answer("RECALLED", "This is an old label design that is no longer used.", serial=code_id)
    s = tc = ai = sr = None
    if not err:
        ref = reference_for(info)
        chA = split_layers(img)[0]
        pts = refine_corners(chA, ref, pts)
        if not info.get("link"):                  # link labels have no anti-copy square
            s, err = score(chA, ref, pts)
    if not err:
        tc = text_check(chA, ref, code_id, pts)
        ai = text_ai.predict(chA, pts, ref)       # None if no model trained for this size
        if tc.get("missing"):
            err = tc["why"]
        else:
            sr = serial_ai.check(chA, pts, ref)       # None: no model, or a label with the older font
    if err:
        print(f"upload {n:04d} FAILED ({img.shape[1]}x{img.shape[0]}): {err}")
        if err.startswith("INVALID"):
            return answer("FAKE", "This is not one of our labels.")
        return answer("RETAKE", err)

    scans, status = db.record_scan(code_id, request.remote_addr)
    if status != "ok":
        print(f"{code_id} -> {status.upper()}")
        return answer("RECALLED", f"This label has been marked {status}. Do not use the product.",
                      serial=code_id)
    if info["product"] is None:                   # details are in the database
        info.update(db.details(code_id) or {"product": "", "batch": "", "expiry": ""})

    ai_ok = ai is None or ai >= TEXT_AI_MIN or not TEXT_AI_ENFORCE
    text_ok = tc["ok"] and (sr is None or sr["ok"] or not SERIAL_AI_ENFORCE)
    copy = (s is not None and s < THRESHOLD) or not ai_ok
    result = "SUSPICIOUS" if copy or not text_ok else "GENUINE"
    message = ("This may be a copy. Try one more photo, closer and sharper." if copy else
               "The printed serial number does not match this label." if not text_ok else
               "The code and the printed number match our records." if info.get("link") else
               "This is an original label.")
    notes = []
    if not info["product"]:
        notes.append("No product details recorded for this serial")
    if scans > SCAN_ALERT:
        notes.append(f"Be careful: this label has been scanned {scans} times")
    if info["expiry"] and info["expiry"] < date.today().isoformat():
        notes.append(f"EXPIRED on {info['expiry']}")
    # Scores are for calibration: in this log only, never shown to the public.
    print(f"upload {n:04d} {code_id} score={'-' if s is None else f'{s:.3f}'} text_shape={tc.get('shape', 0):.2f} "
          f"worst_char={tc.get('worst_char', 0):.2f} text={tc['why']} "
          f"text_ai={'-' if ai is None else f'{ai:.2f}'} "
          f"serial_ai={'-' if sr is None else sr['why']} -> {result}")
    more = {"title": "VALID LABEL"} if info.get("link") and result == "GENUINE" else {}
    return answer(result, message, **more, serial=code_id, product=info["product"],
                  batch=info["batch"], expiry=info["expiry"], notes=notes)


LINK_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">
<title>MAA label check</title><style>
body{font-family:system-ui,sans-serif;max-width:480px;margin:auto;padding:20px 16px;color:#111;text-align:center}
.card{margin-top:16px;border-radius:10px;padding:18px 14px;border:2px solid}.card h1{margin:0 0 8px;font-size:1.9em}
.ok{color:#0a7a3a}.warn{color:#9a5200}.bad{color:#b00020}.card p{color:#111;margin:10px 0}
.num{font-size:1.35em;font-weight:700;letter-spacing:.03em}
table{border-collapse:collapse;margin:12px auto 0;color:#111;text-align:left}td{padding:4px 12px 4px 0}
a.btn{display:block;margin-top:22px;font-size:1.15em;padding:16px;border-radius:10px;background:#1a2b4a;color:#fff;text-decoration:none}
</style></head><body><h2>MAA label check</h2><div class="card {{ look }}"><h1>{{ title }}</h1><p>{{ message }}</p>
{% if serial %}<p class="num">{{ serial }}</p>{% endif %}{% if rows %}<table>{% for k, v in rows %}<tr><td>{{ k }}</td>
<td><b>{{ v }}</b></td></tr>{% endfor %}</table>{% endif %}{% for n in notes %}<p><b>{{ n }}</b></p>{% endfor %}</div>
{% if photo %}<a class="btn" href="/">Check the printed number with a photo</a>{% endif %}</body></html>"""


def link_page(look, title, message, status=200, **more):
    page = render_template_string(LINK_PAGE, look=look, title=title, message=message, **more)
    return page, status, {"Cache-Control": "no-store"}


@app.get(f"/<string(length={keys.CODE_LEN}):code>")
def open_link(code):
    """The page a phone camera opens from the QR."""
    serial = keys.read_link_code(code)
    if not serial or not db.issued(serial) or db.ink(serial) != "link":
        print("link: not one of our codes")
        return link_page("bad", "FAKE", "This is not one of our labels.", 404)
    scans, status = db.record_scan(serial, request.remote_addr)
    print(f"link: {serial} scans={scans} status={status}")
    if status != "ok":
        return link_page("bad", "DO NOT USE", f"This label has been marked {status}. Do not use the product.", serial=serial)
    d = db.details(serial) or {}
    notes = []
    if scans > SCAN_ALERT:
        notes.append(f"Be careful: this label has been scanned {scans} times. It may have been copied.")
    if d.get("expiry") and d["expiry"] < date.today().isoformat():
        notes.append(f"EXPIRED on {d['expiry']}")
    return link_page("warn" if notes else "ok", "CHECK CAREFULLY" if notes else "VALID CODE",
                     "This number is in our records. The number printed on your label must be exactly:",
                     serial=serial, notes=notes, photo=True,
                     rows=[(k.capitalize(), d[k]) for k in ("product", "batch", "expiry") if d.get(k)])


def my_address():
    """This computer's address on the network it uses now. Sends nothing."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))  # UDP: only picks the network, no packet is sent
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


if __name__ == "__main__":
    import sys
    # Wrong network picked? Give the address yourself: python server.py 192.168.1.5
    host = sys.argv[1] if len(sys.argv) > 1 else my_address()
    if host == "127.0.0.1":
        print("Only this computer can use the server. For a phone, connect to Wi-Fi first.")
    serial_ai.load()                              # slow the first time, so do it now
    print(f"Phone address (same Wi-Fi): http://{host}:8765", flush=True)
    app.run(host=host, port=8765)
