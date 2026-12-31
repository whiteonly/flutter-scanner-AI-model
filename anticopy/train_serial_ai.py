"""Train the FasterViT serial reader (see serial_ai.py).

  python train_serial_ai.py --weights best.pt          start from the older 36-character model
  python train_serial_ai.py --weights best.pt --quick  short run for a PC without a GPU
  python train_serial_ai.py --export uploads           turn saved phone photos into training strips

Training pictures are made by the computer: the serial drawn as label.py draws
it, then printed, photographed and cut out (simulated). "other" pictures use
other fonts. Fonts used for testing are never used for training.
Real photos in ai_data/serial/ (from --export) are added automatically; the QR
gives the right answer, so nobody has to label them.
"""
import argparse, glob, os, random, time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import serial_ai as sa

PX, GAP, INK = 45, 4, 26     # same as label.py: font size, extra gap, red level of the ink
TEST_SERIALS = {f"MAA-{n:010d}" for n in (195, 196, 197)}   # real photos of these only test the model
FIRST = "0082.jpg"                    # earlier photos show the older serial font
SCREEN = ("0082.jpg", "0083.jpg")      # photos of a laptop screen, not of a printed label
ODD = "abdeghnrty"           # small Tiki letters: a serial only has capitals
SKIP = ("symbol", "dingbat", "wingding", "webding", "emoji", "icon", "mdl2", "marlett", "tiki",
        "barcode", "music", "math", "cmsy", "cmex", "cmmi", "stix")


# --- fonts ----------------------------------------------------------------------
def _font(path, px):
    return ImageFont.truetype(path, px, layout_engine=ImageFont.Layout.BASIC)


def other_fonts(folders):
    """{family: [files]} of fonts that have real digits and capital A, M."""
    fams = {}
    for d in folders:
        for p in sorted(glob.glob(os.path.join(d, "**", "*.[tToO][tT][fF]"), recursive=True)):
            try:
                f = _font(p, 40)
                name = f.getname()[0].lower()
                pics = {bytes(f.getmask(c)) for c in "0123456789AM"}
            except Exception:
                continue
            if len(pics) == 12 and not any(s in name for s in SKIP):
                fams.setdefault(name.split()[0], []).append(p)
    return fams


# --- simulated photos --------------------------------------------------------------
def draw(serial, path, height=None):
    """The serial at 600 dpi, like the label. height: make capitals this tall."""
    px = PX
    if height:
        b = _font(path, 100).getbbox("M")
        px = max(12, round(100 * height / max(1, b[3] - b[1])))
    f = _font(path, px)
    im = Image.new("L", (int(f.getlength(serial)) + GAP * 14 + 120, px * 3), 255)
    d, x, boxes = ImageDraw.Draw(im), 50, []
    for ch in serial:
        d.text((x, px), ch, fill=INK, font=f)
        if ch != "-":
            boxes.append(d.textbbox((x, px), ch, font=f))
        x = round(x + f.getlength(ch) + GAP)
    return np.array(im, np.float32), np.float32(boxes)


def photo(img, boxes, r):
    """Print it, photograph it, cut it out the way serial_ai.extract() does."""
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s) if s > 0.15 else a
    U = r.uniform
    if U() < 0.5:                                         # ink spreads, or prints thin
        img = (cv2.erode if U() < 0.7 else cv2.dilate)(img, np.ones((2, 2), np.uint8))
    x = blur(img, U(0.4, 1.3))
    paper, ink = U(190, 250), U(20, 90)
    x = ink + (x - INK) / (255 - INK) * (paper - ink)
    f = np.exp(U(np.log(0.45), np.log(1.8)))              # photo pixels per printer dot
    small = cv2.resize(blur(x, 0.4 / f), None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    small = blur(small, U(0.2, 1.0))                      # focus
    if U() < 0.3:                                         # shaky hand
        n = int(r.integers(2, 4)); k = np.eye(n) if U() < 0.5 else np.ones((1, n))
        small = cv2.filter2D(small, -1, k / k.sum())
    h, w = small.shape
    small = small * np.linspace(U(0.7, 1.1), U(0.7, 1.1), w)[None] + r.normal(0, U(1, 7), small.shape)
    small = cv2.imdecode(cv2.imencode(".jpg", np.clip(small, 0, 255), [1, int(U(60, 96))])[1], 0)
    # QR corners are never perfect: shift, tilt and size are a little off
    lo, hi = boxes[:, :2].min(0) - sa.MARGIN, boxes[:, 2:].max(0) + sa.MARGIN
    a, z, sh = np.radians(U(-1.5, 1.5)), sa.ZOOM * U(0.96, 1.04), U(-0.04, 0.04)
    mid = (lo + hi) / 2
    R = np.array([[np.cos(a), -np.sin(a) + sh], [np.sin(a), np.cos(a)]]) * z
    off = (hi - lo) / 2 * sa.ZOOM + r.uniform(-5, 5, 2) * sa.ZOOM - R @ mid
    W, H = np.round((hi - lo) * sa.ZOOM).astype(int)
    strip = cv2.warpAffine(small, np.float32(np.c_[R / f, off]), (int(W), int(H)),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return strip, (boxes - np.r_[lo, lo]) * sa.ZOOM


def random_serial(r):
    """MAA a quarter of the time, otherwise any 3 capitals, so all of A-Z is learned."""
    first = "MAA" if r.random() < 0.25 else "".join(r.choice(list(sa.CLASSES[10:sa.OTHER]), 3))
    return first + "-" + "".join(str(d) for d in r.integers(0, 10, 10))


def make(job):
    """One strip -> 13 crops and their classes. kind: 'ours' or a font file."""
    kind, tiki, seed = job
    r = np.random.default_rng(seed)
    s = random_serial(r)
    answer = [sa.CLASSES.index(c) for c in s if c != "-"]
    if kind == "ours":
        shown = list(s)
        if r.random() < 0.15:                             # a small letter doesn't belong
            i = int(r.integers(0, 3)); shown[i] = r.choice(list(ODD)); answer[i] = sa.OTHER
        img, b = draw("".join(shown), tiki)
    else:
        img, b = draw(s, kind, height=r.uniform(25, 33))
        answer = [sa.OTHER] * sa.N_CHARS
    return sa.crops(*photo(img, b, r)), np.array(answer)


def many(jobs, workers):
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            out = list(ex.map(make, jobs, chunksize=16))
    else:
        out = [make(j) for j in jobs]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


# --- real photos ----------------------------------------------------------------------
def _strip(job):
    p, out = job
    cv2.setNumThreads(1)
    import db, server                                     # needs the keys: run on your own PC only
    img = cv2.imread(p)
    info, pts, err = server.decode(img)
    if err or not db.issued(info["serial"]):
        return 0
    ref = server.reference_for(info)
    if ref["text"]["font_name"] != "tiki":                # older serial font: not used for training
        return 0
    red = server.split_layers(img)[0]
    strip, _ = sa.extract(red, server.refine_corners(red, ref, pts), ref)
    stem = os.path.splitext(os.path.basename(p))[0]
    cv2.imwrite(os.path.join(out, f"tiki_{info['serial']}_{stem}.png"), strip)
    return 1


def export(folder, out="ai_data/serial"):
    """Saved phone photos -> serial strips, named after the serial in their QR.
    Only use photos of real labels, not of labels with a changed number.
    Photos already done are skipped, so run it again after every scan session."""
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(out, exist_ok=True)
    done = {f.rsplit("_", 1)[1][:-4] for f in os.listdir(out)}
    todo = [p for p in sorted(glob.glob(os.path.join(folder, "*.jpg")))
            if os.path.basename(p) not in SCREEN and os.path.splitext(os.path.basename(p))[0] not in done
            and os.path.basename(p) >= FIRST]
    with ProcessPoolExecutor(3) as ex:
        n = sum(ex.map(_strip, [(p, out) for p in todo]))
    print(f"{n} new strips from {len(todo)} photos; {len(os.listdir(out))} in {out}")


def real(folder, tiki, test=False):
    """Tiki strips from export(): the ones to learn from, or the ones kept for testing."""
    X, Y = [], []
    for p in sorted(glob.glob(os.path.join(folder, "*.png"))):
        font, serial = os.path.basename(p).split("_")[:2]
        if font != "tiki" or (serial in TEST_SERIALS) != test:
            continue
        _, b = draw(serial, tiki)
        slots = (b - np.r_[b[:, :2].min(0), b[:, :2].min(0)] + sa.MARGIN) * sa.ZOOM
        X.append(sa.crops(cv2.imread(p, 0), slots))
        Y.append([sa.CLASSES.index(c) for c in serial if c != "-"])
    return X, Y


# --- training ------------------------------------------------------------------------------
def start_from(model, path):
    """Copy the older model; its answers for 0-9 and A-Z are kept too."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd, own = ck.get("state_dict", ck), model.state_dict()
    keep = {k: v.float() if v.is_floating_point() else v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    old = ck.get("classes") if isinstance(ck, dict) else None
    if old and set(sa.CLASSES[:sa.OTHER]) <= set(old):
        rows = [old.index(c) for c in sa.CLASSES[:sa.OTHER]]
        for k in ("head.weight", "head.bias"):
            if k in sd and k not in keep:
                keep[k] = torch.cat([sd[k][rows].float(), sd[k].float().mean(0, keepdim=True)])
    model.load_state_dict(keep, strict=False)
    print(f"started from {path}: {len(keep)} of {len(own)} parts copied")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", metavar="FOLDER", help="make strips from phone photos, then stop")
    ap.add_argument("--font", default=os.path.join(sa.HERE, "fonts", "tiki-tide.regular.otf"))
    ap.add_argument("--other-fonts", nargs="+", default=["C:/Windows/Fonts"])
    ap.add_argument("--weights", help="older .pt to start from (much faster than from zero)")
    ap.add_argument("--real", default="ai_data/serial"); ap.add_argument("--out", default=sa.MODEL_PATH)
    ap.add_argument("--strips", type=int, default=3000, help="simulated serials per epoch")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="CPU: few pictures, only the upper layers learn")
    a = ap.parse_args()
    if a.export:
        return export(a.export)
    if a.quick:
        a.strips, a.epochs, a.batch = 130, 1, 16
    import torch, torch.nn as nn
    torch.manual_seed(1); random.seed(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"

    fams = other_fonts(a.other_fonts)
    names = sorted(fams); random.shuffle(names)
    # Consolas (the older labels) stays a test font: real photos of it exist.
    test = [n for n in names if n == "consolas"] + [n for n in names if n != "consolas"][:max(3, len(names) // 5)]
    learn = [n for n in names if n not in test]
    assert len(learn) >= 5, "too few other fonts found: add a folder of .ttf/.otf files with --other-fonts"
    print(f"{len(learn)} other font families to learn from, {len(test)} kept for testing")

    def jobs(n, families, seed):                          # two thirds ours, one third other fonts
        r = random.Random(seed)
        return [(("ours" if i % 3 else r.choice(fams[r.choice(families)])), a.font, seed * 1_000_000 + i) for i in range(n)]

    n_test = 30 if a.quick else 300
    jt = jobs(n_test, test, 999); Xt, Yt = many(jt, a.workers)
    ours = np.array([j[0] == "ours" for j in jt])
    RX, RY = real(a.real, a.font)
    VX, VY = real(a.real, a.font, test=True)
    print(f"real photos: {len(RX)} to learn from, {len(VX)} kept for testing")

    model = sa.build_model()
    if a.weights:
        start_from(model, a.weights)
    else:
        print("training from zero")
    model.to(dev)
    low = [model.patch_embed, model.levels[0], model.levels[1]] if a.quick else []
    for m in low:
        m.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, a.lr, weight_decay=0.05)
    per_epoch = ((a.strips + 3 * len(RX)) * sa.N_CHARS) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * per_epoch, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)

    def answers(X):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), a.batch):
                with torch.autocast(dev.type, enabled=amp):
                    out.append(model(sa.to_input(torch.from_numpy(X[i:i + a.batch]).to(dev))).float().cpu().numpy())
        return np.concatenate(out)

    best = -1
    for ep in range(a.epochs):
        t0 = time.time()
        X, Y = many(jobs(a.strips, learn, ep + 1), a.workers)   # new pictures every epoch
        X = np.concatenate([X] + [np.stack(RX)] * 3 if RX else [X]).reshape(-1, sa.CROP, sa.CROP)
        Y = np.concatenate([Y] + [np.stack(RY)] * 3 if RY else [Y]).reshape(-1)
        order, total = np.random.default_rng(ep).permutation(len(X)), 0.0
        model.train()
        for m in low:
            m.eval()
        for s in range(per_epoch):
            i = order[s * a.batch:(s + 1) * a.batch]
            x, y = sa.to_input(torch.from_numpy(X[i]).to(dev)), torch.from_numpy(Y[i]).to(dev)
            with torch.autocast(dev.type, enabled=amp):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); total += loss.item()
            if s % 20 == 0:
                print(f"  step {s}/{per_epoch} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        lg = answers(Xt.reshape(-1, sa.CROP, sa.CROP)).reshape(len(Xt), sa.N_CHARS, -1)
        acc = (lg.argmax(2) == Yt).mean()
        res = [sa.judge(l) for l in lg]
        clean = [i for i in range(len(res)) if ours[i] and (Yt[i] != sa.OTHER).all()]
        read = np.mean(["".join(sa.CLASSES[c] for c in Yt[i]) == res[i][0].replace("-", "") for i in clean])
        f_ok = np.mean([res[i][2] > 0 for i in clean]); f_no = np.mean([res[i][2] <= 0 for i in np.where(~ours)[0]])
        print(f"epoch {ep + 1}/{a.epochs}  loss {total / per_epoch:.3f}  characters right {acc:.1%}  "
              f"whole serial right {read:.1%}  our font accepted {f_ok:.1%}  other fonts rejected {f_no:.1%}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        rank = read + f_ok + f_no + acc
        if VX:
            vl = answers(np.concatenate(VX)).reshape(len(VX), sa.N_CHARS, -1)
            vr = [sa.judge(l) for l in vl]
            r_read = np.mean(["".join(sa.CLASSES[c] for c in y) == v[0].replace("-", "") for y, v in zip(VY, vr)])
            r_font = np.mean([v[2] > 0 for v in vr])
            print(f"    REAL test photos ({len(VX)}): whole serial right {r_read:.1%}  our font accepted {r_font:.1%}", flush=True)
        if rank >= best:
            best = rank
            sd = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
            torch.save({"state_dict": sd, "classes": sa.CLASSES, "model": "faster_vit_0_224"}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
