"""AI reader for the serial number under the QR (Tiki Tide font), using FasterViT.

  1. extract()  the QR corners say where the serial is, so no ROI is needed
  2. find()     cut the 13 characters apart (3 letters and 10 digits; the dash is skipped)
  3. FasterViT  names each character: 0-9, A-Z, or "other" (not our font)
  4. check()    compares what it read with the serial inside the signed QR

It reads the number and recognises the font. It does NOT detect photocopies:
a photocopy has the same characters in the same font.

  serial_ai.pt         the trained model (made by train_serial_ai.py)
This file needs no secret keys, so it is safe to use on Kaggle.
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "serial_ai.pt")
CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["other"]   # "other" is always last
OTHER = len(CLASSES) - 1
LAYOUT = "LLLDDDDDDDDDD"     # L = letter, D = digit (without the dash)
N_CHARS = len(LAYOUT)
MARGIN = 10                  # blank printer dots kept around the serial
ZOOM = 2                     # strip pixels per printer dot
CROP = 96                    # each character crop is CROP x CROP...
INPUT = 224                  # ...enlarged to what FasterViT expects
CONF_MIN = 0.80              # below this a character counts as unsure
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# --- 1. cut the serial out of the photo ---------------------------------------
def extract(gray, pts, ref_label):
    """gray: red channel of the photo, pts: QR corners. Returns the strip and
    where each character should be in it (x0, y0, x1, y1)."""
    t, S = ref_label["text"], ref_label["S"]
    c = np.float32([b for b, ch in zip(t["chars"], ref_label["serial"]) if ch != "-"])
    ox, oy = c[:, 0].min() - MARGIN, c[:, 1].min() - MARGIN
    w, h = c[:, 2].max() + MARGIN - ox, c[:, 3].max() + MARGIN - oy
    sq = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    dst = (sq - np.float32([t["strip_x"] + ox, t["strip_y"] + oy])) * ZOOM
    H = cv2.getPerspectiveTransform(np.float32(pts), np.float32(dst))
    k = np.linalg.norm(pts[1] - pts[0]) / (S * ZOOM)     # photo sharper than the strip: smooth first
    if k > 1.5:
        gray = cv2.GaussianBlur(gray, (0, 0), 0.4 * k)
    strip = cv2.warpPerspective(gray, H, (round(w * ZOOM), round(h * ZOOM)),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return strip, (c - [ox, oy, ox, oy]) * ZOOM


# --- 2. cut the characters apart ------------------------------------------------
def _ink(strip):
    g = cv2.GaussianBlur(strip, (3, 3), 0)
    block = (strip.shape[0] // 2 * 2 + 1)
    drop = max(8, 0.25 * float(np.percentile(g, 95) - np.percentile(g, 3)))
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, drop)


def find(strip, slots):
    """13 character boxes, left to right. Uses the ink itself; if characters
    touch or are broken, uses the places where they were printed."""
    mask = _ink(strip)
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H = float(np.median(slots[:, 3] - slots[:, 1]))
    parts = sorted([list(s[:4]) for s in st[1:] if s[4] > 0.004 * H * H], key=lambda s: s[0])
    boxes = []
    for x, y, w, h in parts:                         # join pieces of one broken character
        if boxes:
            b = boxes[-1]
            if min(b[2], x + w) - max(b[0], x) > 0.5 * min(b[2] - b[0], w):
                boxes[-1] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
                continue
        boxes.append([x, y, x + w, y + h])
    boxes = [b for b in boxes if 0.7 * H < b[3] - b[1] < 1.4 * H and b[2] - b[0] < 1.6 * H]     # W is the widest
    if len(boxes) == N_CHARS:
        return np.float32(boxes)
    # Slide the printed places over the ink, sideways and up/down, to the best fit.
    want = np.zeros(mask.shape, np.float32)
    for l, t, r, b in slots.astype(int):
        want[max(0, t):b, max(0, l):r] = 1
    r = MARGIN * ZOOM - 2
    seen = cv2.copyMakeBorder(mask, r, r, r, r, cv2.BORDER_CONSTANT, value=0).astype(np.float32) / 255
    _, _, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(seen, want, cv2.TM_CCORR))
    return slots + np.float32([dx - r, dy - r, dx - r, dy - r])


def crop_char(strip, box):
    """Square CROP x CROP picture of one character. Training and checking both
    use this, so the model always sees the same kind of picture."""
    l, t, r, b = box
    side = max(r - l, b - t) * 1.3
    cx, cy, k = (l + r) / 2, (t + b) / 2, CROP / side
    A = np.float32([[k, 0, CROP / 2 - k * cx], [0, k, CROP / 2 - k * cy]])
    c = cv2.warpAffine(strip, A, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lo, hi = np.percentile(c, (2, 98))
    return np.clip((c.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)


def crops(strip, slots):
    return np.stack([crop_char(strip, b) for b in find(strip, slots)])


# --- 3. FasterViT ---------------------------------------------------------------
def build_model(name="faster_vit_0_224", n=len(CLASSES)):
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    from fastervit import create_model               # pip install fastervit
    return create_model(name, pretrained=False, num_classes=n)


def to_input(batch):
    """uint8 crops (N x CROP x CROP tensor) -> what FasterViT expects."""
    import torch
    x = batch[:, None].float() / 255
    x = torch.nn.functional.interpolate(x, (INPUT, INPUT), mode="bilinear", align_corners=False)
    m, s = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x.expand(-1, 3, -1, -1) - m) / s


_model = None


def load(path=MODEL_PATH):
    global _model
    if _model is None and os.path.exists(path):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = build_model(ck["model"], len(ck["classes"]))
        m.classes = ck["classes"]                    # an older model may know fewer letters
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
        _model = m.eval()
    return _model


def judge(logits, classes=CLASSES):
    """logits: 13 x classes -> text, confidence of each character, font score
    (above 0: our font)."""
    lg = np.asarray(logits, np.float64)
    top = lg.max(1, keepdims=True)
    logsum = lambda a: np.log(np.exp(a - top).sum(1)) + top[:, 0]
    font = logsum(lg[:, :-1]) - lg[:, -1]       # evidence for "our font", per character
    text, conf = "", []
    for row, kind in zip(lg, LAYOUT):
        ok = [i for i, c in enumerate(classes[:-1]) if c.isdigit() == (kind == "D")]
        p = np.exp(row[ok] - row[ok].max()); p /= p.sum()
        text += classes[ok[int(p.argmax())]]; conf.append(float(p.max()))
    return text[:3] + "-" + text[3:], conf, float(np.clip(font, -6, 6).mean())


# --- 4. compare with the QR -------------------------------------------------------
def check(gray, pts, ref_label):
    """None if there is no trained model, or the label has the older font."""
    if ref_label["text"]["font_name"] != "tiki" or load() is None:
        return None
    import torch
    with torch.no_grad():
        lg = load()(to_input(torch.from_numpy(crops(*extract(gray, pts, ref_label))))).numpy()
    text, conf, font = judge(lg, load().classes)
    why = []
    if font <= 0:
        why.append("font is not Tiki Tide")
    if text != ref_label["serial"]:
        why.append(f"reads {text}")
    elif min(conf) < CONF_MIN:
        why.append(f"unsure of a character ({min(conf):.0%})")
    return {"ok": not why, "why": "; ".join(why) or "matches", "text": text, "conf": min(conf), "font": font}
