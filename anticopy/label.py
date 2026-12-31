"""Draws a label from its details alone. Fully deterministic: the same
serial, product, batch, expiry and key ID always give the same image, pattern
and serial-text reference. generate.py uses it to print labels; server.py uses
it to recreate the reference when checking a photo, so nothing is stored per
label.

Keep this file, the logo and the font identical on every machine that
generates or verifies labels.
"""
import os
from functools import lru_cache
import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont
import keys

HERE = os.path.dirname(os.path.abspath(__file__))
DPI = 600          # printer resolution you will print at
LABEL_CM = 3.0     # finished label is LABEL_CM x LABEL_CM (square)
SIDE = round(LABEL_CM / 2.54 * DPI)   # the same in printer dots (709)
CELL = 3           # printer dots per pattern cell: 0.13 mm. Tested for 3 cm labels:
                   # best gap between originals and copies. Re-test if LABEL_CM changes.
QUIET = 4          # QR quiet zone, in modules
SMALL_CM = 2.5     # small label (serial only, details in the database): same QR square
SMALL_SIDE = round(SMALL_CM / 2.54 * DPI)   # and dot size as the 3 cm label
SMALL_VERSION = 8  # its QR is 49 squares wide instead of 57
MIN_VERSION = 10   # smallest QR size used; grows automatically if the data needs it
TEXT_BOXES = 5     # font size of the serial under the QR, in QR modules
HOLE = 11          # window (modules) holding the secret pattern, right edge
LOGO = os.path.join(HERE, "logo.webp")  # logo shown in the centre ("" for none)
LOGO_HOLE = 15     # centre window (modules) for the logo
B_GREEN = 175      # green level of layer B ink: balances greyscale darkness with layer A
TEXT_RGB = (26, 43, 74)
FONTS = ("consolab.ttf", "arialbd.ttf", "DejaVuSansMono-Bold.ttf", "arial.ttf")   # older labels
TIKI = os.path.join(HERE, "fonts", "tiki-tide.regular.otf")   # serial font of new labels
TIKI_GAP = 4       # extra dots between Tiki characters, so ink spread doesn't join them


@lru_cache(maxsize=8)
def _logo(size):
    """Crop the logo to its content and fit it in a size x size square."""
    im = Image.open(LOGO).convert("RGB")
    a = np.array(im)
    ys, xs = np.where(a.min(axis=2) < 200)
    im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    im.thumbnail((size, size), Image.LANCZOS)
    a = np.array(im)
    a[a.min(axis=2) > 225] = 255          # flatten off-white background
    return Image.fromarray(a)


@lru_cache(maxsize=8)
def font(px, name="consolas"):
    if name == "tiki":                    # no fallback: a wrong font would print bad labels
        return ImageFont.truetype(TIKI, px, layout_engine=ImageFont.Layout.BASIC)
    for name in FONTS:
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default(size=px)


def _qr(text, version=None):
    # High error correction (30%) lets each layer still decode with parts of
    # it replaced by the logo and the secret pattern.
    qr = qrcode.QRCode(version=version, border=0,
                       error_correction=qrcode.constants.ERROR_CORRECT_H)
    qr.add_data(text)
    qr.make(fit=version is None)
    return qr


def _serial_text(label, serial, q, fh, fname="consolas"):
    """Serial in dark navy below the QR, under the quiet zone (which stays
    white). Returns the new image and the reference used to check the print."""
    W, H = label.size
    out = Image.new("RGB", (W, H + int(fh * 1.6)), (255, 255, 255))
    out.paste(label, (0, 0))
    d = ImageDraw.Draw(out)
    f = font(fh, fname)
    gap = TIKI_GAP if fname == "tiki" else 0
    tw = d.textlength(serial, font=f) + gap * (len(serial) - 1)
    x0, y0 = (W - tw) / 2, H - q // 3
    at = [x0 + d.textlength(serial[:i], font=f) + gap * i for i in range(len(serial))]
    if gap:
        at = [round(x) for x in at]
        for x, ch in zip(at, serial):
            d.text((x, y0), ch, fill=TEXT_RGB, font=f)
    else:
        d.text((x0, y0), serial, fill=TEXT_RGB, font=f)

    strip_top = H - q // 2
    strip = np.array(out.crop((0, strip_top, W, out.size[1])).convert("L"))
    chars = []
    for i, ch in enumerate(serial):
        l, t, r, b = d.textbbox((at[i], y0), ch, font=f)
        chars.append([round(l), round(t - strip_top), round(r), round(b - strip_top)])
    ref = {"strip_x": -q, "strip_y": strip_top - q,        # relative to the QR symbol
           "strip_w": W, "strip_h": out.size[1] - strip_top,
           "chars": chars, "font": getattr(f, "path", "default"), "px": fh,
           "font_name": fname,
           "strip": strip}
    return out, ref


def build(serial, product=None, batch=None, expiry=None, kid=keys.CURRENT_KID, black=False,
          font_name="consolas"):
    """With no product: the small label, holding only the serial.
    black: one black QR (the signed serial) instead of two colour layers.
    font_name: "tiki" (new labels) or "consolas" (older ones), for the serial text.
    Returns a dict: image (PIL), S, P, px, py, pattern, text, version."""
    small = product is None
    fields = keys.pack_small(serial) if small else keys.pack(serial, product, batch, expiry or "")
    side_px = SMALL_SIDE if small else SIDE
    textB = keys.sign_layer_b(fields, kid)      # layer B: fields + Ed25519 -> orange ink
    # layer A: AES-GCM -> cyan ink. A black label has only the signed code.
    textA = textB if black else keys.encrypt_layer_a(fields, kid)
    # Both layers must be the same size to overlap exactly.
    version = max(SMALL_VERSION if small else MIN_VERSION, _qr(textA).version, _qr(textB).version)
    A = np.array(_qr(textA, version).modules, dtype=bool)
    B = np.array(_qr(textB, version).modules, dtype=bool)
    mods = A.shape[0]

    # Cyan removes red light, orange removes blue light (and some green, so
    # both layers look equally dark in greyscale and a normal reader sees noise).
    rgb = np.full((mods, mods, 3), 255, np.uint8)
    rgb[..., 0][A] = 0
    rgb[..., 2][B] = 0
    rgb[..., 1][B] = 0 if black else B_GREEN
    # Largest whole number of dots per module that fits QR + white border + text.
    BOX = side_px // (mods + 2 * QUIET + int(TEXT_BOXES * 1.6))
    q = QUIET * BOX
    S = mods * BOX
    label = Image.new("RGB", (S + 2 * q, S + 2 * q), (255, 255, 255))
    label.paste(Image.fromarray(rgb).resize((S, S), Image.NEAREST), (q, q))
    mid = (mods - LOGO_HOLE) // 2
    assert mods - HOLE > mid + LOGO_HOLE, "logo and pattern windows overlap"

    if LOGO and os.path.exists(LOGO):
        lp, side = q + mid * BOX, LOGO_HOLE * BOX
        label.paste((255, 255, 255), (lp, lp, lp + side, lp + side))
        inner = side - 2 * BOX
        logo = _logo(inner)
        label.paste(logo, (lp + BOX + (inner - logo.size[0]) // 2,
                           lp + BOX + (inner - logo.size[1]) // 2))

    # Anti-copy pattern: random-looking, but recreated from the serial with the
    # secret pattern key, so it never needs to be stored.
    hx, hy = mods - HOLE, (mods - HOLE) // 2
    n = ((HOLE - 2) * BOX) // CELL
    P = n * CELL
    px, py = (hx + 1) * BOX, (hy + 1) * BOX
    rng = np.random.default_rng(keys.pattern_seed(serial, kid))
    pattern = rng.integers(0, 2, (n, n), dtype=np.uint8)
    pimg = Image.fromarray(((1 - pattern) * 255).astype(np.uint8)).resize((P, P), Image.NEAREST)
    label.paste((255, 255, 255), (q + hx * BOX, q + hy * BOX,
                                  q + (hx + HOLE) * BOX, q + (hy + HOLE) * BOX))
    label.paste(pimg.convert("RGB"), (q + px, q + py))

    symbol = np.array(label.crop((q, q, q + S, q + S)))[..., 0]   # red channel, for alignment
    label, text = _serial_text(label, serial, q, TEXT_BOXES * BOX, font_name)
    # Centre on the exact square; positions are measured from the QR, so the
    # extra white border changes nothing for the checks.
    page = Image.new("RGB", (side_px, side_px), (255, 255, 255))
    page.paste(label, ((side_px - label.size[0]) // 2, (side_px - label.size[1]) // 2))
    label = page
    return {"image": label, "S": S, "P": P, "px": px, "py": py,
            "pattern": pattern, "serial": serial, "text": text, "version": version,
            "box": BOX, "symbol": cv2.resize(symbol, (456, 456), interpolation=cv2.INTER_AREA)}


# --- Current design: a simple QR with a web link ------------------------------
LINK_TEXT = 45          # serial text height in printer dots (the AI reader is trained on this)


def address():
    """Server address to print: link_address.txt if you made one (your domain
    name), otherwise this computer's address on the Wi-Fi it uses now."""
    path = os.path.join(HERE, "link_address.txt")
    if os.path.exists(path):
        return open(path, encoding="utf-8").read().strip().rstrip("/")
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))              # sends nothing, only picks the network
            return f"http://{s.getsockname()[0]}:8765"
        except OSError:
            return "http://127.0.0.1:8765"


def link(serial, url, kid=keys.CURRENT_KID):
    # Capital letters pack tighter, so the QR needs fewer squares.
    return f"{url}/{keys.link_code(serial, kid)}".upper()


def build_link(serial, url, kid=keys.CURRENT_KID):
    """2.5 cm label: QR with the link, logo in the middle, serial below."""
    m = np.array(_qr(link(serial, url, kid)).modules, dtype=bool)
    mods = m.shape[0]
    box = int((SMALL_SIDE - 1.6 * LINK_TEXT) // (mods + 2 * QUIET))
    q, S = QUIET * box, mods * box
    out = Image.new("RGB", (S + 2 * q, S + 2 * q), (255, 255, 255))
    out.paste(Image.fromarray(np.where(m, 0, 255).astype(np.uint8)).resize((S, S), Image.NEAREST).convert("RGB"), (q, q))
    hole = 9 if mods <= 37 else 11                  # about 7% of the QR; it can lose far more
    lp, side = q + (mods - hole) // 2 * box, hole * box
    out.paste((255, 255, 255), (lp, lp, lp + side, lp + side))
    logo = _logo(side - box)
    out.paste(logo, (lp + (side - logo.size[0]) // 2, lp + (side - logo.size[1]) // 2))
    symbol = np.array(out.crop((q, q, q + S, q + S)))[..., 0]
    out, text = _serial_text(out, serial, q, LINK_TEXT, "tiki")
    page = Image.new("RGB", (SMALL_SIDE, SMALL_SIDE), (255, 255, 255))
    page.paste(out, ((SMALL_SIDE - out.size[0]) // 2, (SMALL_SIDE - out.size[1]) // 2))
    return {"image": page, "S": S, "serial": serial, "text": text, "box": box, "version": (mods - 17) // 4,
            "symbol": cv2.resize(symbol, (456, 456), interpolation=cv2.INTER_AREA)}
