"""AI check on the serial-number text only: is it the ORIGINAL print, or a
COPY (photocopy, scan-and-reprint, photo-and-reprint)?

Copies lose the fine edge detail of the original print: edges get softer or
blockier, ink spreads, inkjet/laser reprints add halftone dots and toner
speckle. A small neural network (CNN) looks at small patches of the serial
text and votes; the label's score is the average over all patches.

  text_ai.pt           the trained model (made by train_text_ai.py)
  extract(...)         cut the serial text out of a phone photo, normalised
  predict(...)         probability (0-1) that the text is the original print
"""
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "text_ai.pt")
TEXT_H = 32          # serial text is resized to this height (px)...
CROP_H = 48          # ...inside a crop this high (margin above and below)
PATCH = 40           # the network looks at PATCH x PATCH squares
STRIDE = 16


class TextNet(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
        self.body = nn.Sequential(*c(1, 24), *c(24, 24), nn.MaxPool2d(2),
                                  *c(24, 48), *c(48, 48), nn.MaxPool2d(2),
                                  *c(48, 64), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, 1)

    def forward(self, x):                       # x: N x 1 x PATCH x PATCH, 0..1
        return self.head(self.body(x).flatten(1)).squeeze(1)   # logit: >0 = original


def normalize(crop):
    """Resize to CROP_H high and stretch contrast (lighting-independent)."""
    h, w = crop.shape
    crop = cv2.resize(crop, (max(PATCH, round(w * CROP_H / h)), CROP_H),
                      interpolation=cv2.INTER_AREA if h > CROP_H else cv2.INTER_CUBIC)
    lo, hi = np.percentile(crop, (1, 99))
    return np.clip((crop.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1).astype(np.float32)


def patches(norm):
    xs = range(0, norm.shape[1] - PATCH + 1, STRIDE)
    return np.stack([norm[:PATCH, x:x + PATCH] for x in xs])[:, None]


def text_region(ref_label):
    """Box (symbol coordinates, label px) around the serial characters plus
    margin, so the text fills TEXT_H of CROP_H."""
    t = ref_label["text"]
    cx0 = min(c[0] for c in t["chars"]); cx1 = max(c[2] for c in t["chars"])
    cy0 = min(c[1] for c in t["chars"]); cy1 = max(c[3] for c in t["chars"])
    m = (cy1 - cy0) * (CROP_H - TEXT_H) / (2 * TEXT_H)
    return (t["strip_x"] + cx0 - m, t["strip_y"] + cy0 - m,
            t["strip_x"] + cx1 + m, t["strip_y"] + cy1 + m)


def extract(gray, pts, ref_label):
    """Cut the serial text out of a phone photo (gray: the red channel, pts:
    QR corners). Keeps the photo's own resolution until normalize()."""
    S = ref_label["S"]
    x0, y0, x1, y1 = text_region(ref_label)
    f = min(1.0, np.linalg.norm(pts[1] - pts[0]) / S)
    dst = (np.float32([[0, 0], [S, 0], [S, S], [0, S]]) - [x0, y0]) * f
    H = cv2.getPerspectiveTransform(np.float32(pts), np.float32(dst))
    crop = cv2.warpPerspective(gray, H, (int((x1 - x0) * f), int((y1 - y0) * f)),
                               flags=cv2.INTER_LINEAR, borderValue=255)
    return normalize(crop)


_model = None


def load():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        m = TextNet()
        saved = torch.load(MODEL_PATH, map_location="cpu")
        m.load_state_dict(saved["state"])
        m.text_px = saved["text_px"]        # text size it was trained on
        _model = m.eval()
    return _model


@torch.no_grad()
def score_norm(norm, model=None):
    model = model or load()
    p = torch.sigmoid(model(torch.from_numpy(patches(norm))))
    return float(p.mean())


def predict(gray, pts, ref_label):
    """Probability that the serial text is an original print, or None if no
    model has been trained for this label's text size."""
    if (load() is None or load().text_px != ref_label["text"]["px"]
            or ref_label["text"]["font_name"] != "consolas"):   # it only learned the old font
        return None
    return score_norm(extract(gray, pts, ref_label))


def render(serial, font, rgb):
    """The serial as printed (600 dpi), red channel (what the server reads),
    with the characters' bounding box."""
    w = int(font.getlength(serial)) + 80
    im = Image.new("RGB", (w, int(font.size * 2.2)), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((40, font.size * 0.5), serial, fill=rgb, font=font)
    # same box definition as label.py's character boxes (font metrics)
    return np.array(im)[..., 0], d.textbbox((40, font.size * 0.5), serial, font=font)
