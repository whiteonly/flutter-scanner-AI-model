"""Train the serial-text copy detector (text_ai.py).

Training data:
  1. Simulated (always): the serial is rendered exactly as label.py prints it,
     then passed through a simulated printer and phone camera (ORIGINAL), or
     through printer -> photocopier / scanner+inkjet / phone-photo+reprint ->
     printer -> phone camera (COPY).
  2. Real phone photos (strongly recommended, used when present):
       ai_data/genuine/*.jpg   photos of real printed labels
       ai_data/copy/*.jpg      photos of photocopies / reprints of labels
     Whole-label photos, like the ones taken on /scan. Real photos count
     REAL_WEIGHT times more than simulated ones.

Usage:  python train_text_ai.py            (about 5-10 minutes on a CPU)
"""
import glob, os, random, sys
import cv2
import numpy as np
import torch
import torch.nn as nn
import label, text_ai

N_SIM = 2500          # simulated samples per class
REAL_WEIGHT = 20      # each real photo counts this many times
EPOCHS = 8
TEXT_PX = label.build("MAA-0000000001", "P", "B")["text"]["px"]   # text size on the label
rng = np.random.default_rng(1)
U = lambda a, b: float(rng.uniform(a, b))


# --- simulation (all at 600 dpi, 0 = ink, 255 = paper) ----------------------
def print_sim(img, spread=(0.4, 1.0)):
    """Printer: ink spread (blur + dot gain), density and paper noise."""
    x = cv2.GaussianBlur(img.astype(np.float32), (0, 0), U(*spread))
    if rng.random() < 0.5:                                  # dot gain
        x = cv2.erode(x, np.ones((2, 2), np.uint8))
    x = x * U(0.95, 1.0) + rng.normal(0, U(1, 4), x.shape)
    return np.clip(x, 0, 255)


def halftone(x):
    """Inkjet / laser reprint: tone rendered as dots."""
    if rng.random() < 0.5:                                  # ordered dither
        n = int(rng.choice([4, 6, 8]))
        bayer = np.argsort(rng.random(n * n)).reshape(n, n) / (n * n) * 255
        th = np.tile(bayer, (x.shape[0] // n + 1, x.shape[1] // n + 1))[:x.shape[0], :x.shape[1]]
        return np.where(x > th, 255.0, 0.0)
    noise = rng.uniform(-90, 90, x.shape)                   # stochastic dots
    return np.where(x + noise > 128, 255.0, 0.0)


def resample(x, dpi):
    s = dpi / 600
    small = cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (x.shape[1], x.shape[0]),
                      interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST]))


def jpeg(x, q):
    ok, b = cv2.imencode(".jpg", np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(b, cv2.IMREAD_GRAYSCALE).astype(np.float32)


def copy_sim(x):
    kind = rng.integers(3)
    if kind == 0:                                           # photocopier / laser
        x = resample(cv2.GaussianBlur(x, (0, 0), U(0.5, 1.2)), U(200, 400))
        x = 255 / (1 + np.exp(-(x - U(100, 160)) / U(12, 30)))      # contrast boost
        x = np.where(rng.random(x.shape) < U(0, 0.004), 0, x)       # toner specks
        x = print_sim(x, (0.5, 1.4))
    elif kind == 1:                                         # scanner + inkjet
        x = resample(cv2.GaussianBlur(x, (0, 0), U(0.4, 1.0)), U(300, 600))
        x = jpeg(x, U(60, 95))
        if rng.random() < 0.8:
            x = halftone(x)
        x = print_sim(x, (0.5, 1.2))
    else:                                                   # phone photo + reprint
        x = resample(cv2.GaussianBlur(x, (0, 0), U(0.8, 2.0)), U(150, 300))
        x = jpeg(x + rng.normal(0, 4, x.shape), U(50, 90))
        if rng.random() < 0.5:                              # sharpening applied by the faker
            x = cv2.addWeighted(x, 1.8, cv2.GaussianBlur(x, (0, 0), 2), -0.8, 0)
        if rng.random() < 0.6:
            x = halftone(np.clip(x, 0, 255))
        x = print_sim(x, (0.5, 1.2))
    return np.clip(x, 0, 255)


def camera_sim(x, box):
    """Phone photo of the 600 dpi print, then the same crop + normalise as the
    server (with small alignment errors)."""
    f = U(0.3, 0.9)                                         # photo px per print dot
    x = cv2.GaussianBlur(x, (0, 0), U(0.3, 1.3) / f)        # lens / focus blur
    x = cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = x.shape
    x = x * np.linspace(U(0.75, 1), U(0.75, 1), w)[None, :] + U(-20, 10)    # lighting
    x = x + rng.normal(0, U(1.5, 6), x.shape)
    x = jpeg(x, U(70, 96))
    # crop like text_ai.extract, with jitter for imperfect QR corners
    l, t, r, b = [v * f for v in box]
    m = (b - t) * (text_ai.CROP_H - text_ai.TEXT_H) / (2 * text_ai.TEXT_H)
    j = (b - t) * 0.08
    src = np.float32([[l - m, t - m], [r + m, t - m], [r + m, b + m]]) + rng.normal(0, j, (3, 2))
    W, H = int(r - l + 2 * m), int(b - t + 2 * m)
    A = cv2.getAffineTransform(src.astype(np.float32), np.float32([[0, 0], [W, 0], [W, H]]))
    crop = cv2.warpAffine(x, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
    return text_ai.normalize(np.clip(crop, 0, 255).astype(np.uint8))


def simulated(n, original):
    font = label.font(TEXT_PX)
    out = []
    for _ in range(n):
        serial = f"MAA-{rng.integers(0, 10**10):010d}"
        img, box = text_ai.render(serial, font, label.TEXT_RGB)
        x = print_sim(img)
        if not original:
            x = copy_sim(x)
        out.append(camera_sim(x, box))
    return out


# --- real photos ------------------------------------------------------------
def real(folder):
    import server                                           # reuse its QR reading
    out = []
    for p in sorted(glob.glob(os.path.join("ai_data", folder, "*.*"))):
        img = cv2.imread(p)
        info, pts, err = server.decode(img) if img is not None else (None, None, "unreadable")
        if err:
            print(f"  skip {p}: {err}")
            continue
        ref = server.reference(info["serial"], info["product"], info["batch"], info["expiry"], info["kid"])
        out.append(text_ai.extract(server.split_layers(img)[0], pts, ref))
    print(f"  {len(out)} real {folder} photos")
    return out


def to_patches(crops, y, weight=1):
    P = [text_ai.patches(c) for c in crops]
    if not P:
        return np.zeros((0, 1, text_ai.PATCH, text_ai.PATCH), np.float32), np.zeros(0, np.float32)
    X = np.concatenate(P * weight)
    return X.astype(np.float32), np.full(len(X), y, np.float32)


if __name__ == "__main__":
    torch.manual_seed(1)
    print("simulating training data...")
    gen, cop = simulated(N_SIM, True), simulated(N_SIM, False)
    val_gen, val_cop = simulated(300, True), simulated(300, False)
    real_gen, real_cop = real("genuine"), real("copy")

    parts = [to_patches(gen, 1), to_patches(cop, 0),
             to_patches(real_gen, 1, REAL_WEIGHT), to_patches(real_cop, 0, REAL_WEIGHT)]
    X = torch.from_numpy(np.concatenate([p[0] for p in parts]))
    Y = torch.from_numpy(np.concatenate([p[1] for p in parts]))
    print(f"training on {len(X)} patches")

    model = text_ai.TextNet()
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EPOCHS * (len(X) // 256 + 1))
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X))
        tot = 0
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            xb = X[idx]
            if random.random() < 0.5:
                xb = xb.flip(3)                             # mirror: texture, not letters
            loss = lossf(model(xb), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        sg = [text_ai.score_norm(c, model) for c in val_gen]
        sc = [text_ai.score_norm(c, model) for c in val_cop]
        acc = (np.mean(np.array(sg) > 0.5) + np.mean(np.array(sc) <= 0.5)) / 2
        print(f"epoch {ep + 1}: loss {tot / len(X):.3f}  held-out accuracy {acc:.1%} "
              f"(original median {np.median(sg):.2f}, copy median {np.median(sc):.2f})")
        torch.save({"state": model.state_dict(), "text_px": TEXT_PX}, text_ai.MODEL_PATH)
    torch.save({"state": model.state_dict(), "text_px": TEXT_PX}, text_ai.MODEL_PATH)   # final
    print("saved", text_ai.MODEL_PATH)
