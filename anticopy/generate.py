"""Create labels, 2.5 x 2.5 cm: a QR with a web link that the server opens, the
logo, and the serial number. The link holds the serial and a short secret code.

The server address is printed in the QR and can't change later. For real
products put your own domain name in link_address.txt (https://...). Without
that file, this computer's Wi-Fi address is used: only good for testing.

Product, batch and expiry are not in the QR: labels.db keeps them once per batch.
Nothing is stored per label: the server recreates each label's reference from
its serial and the secret keys. Back up labels.db and keys/.

Usage:
  python generate.py 10 --product "MAA 500ml" --batch B2612
  python generate.py 10 --product "MAA 500ml" --batch B2612 --expiry 2027-12-31
  python generate.py 1000 --product X --batch Y --workers 8     (parallel)
Output: labels/<serial>.png, plus an A4 PDF with the labels at exact size.
Print the PDF at "Actual size" / 100%. Don't print the PNGs from a
photo viewer: it enlarges them and cuts off the QR's edges.
"""
import argparse, os, re
from concurrent.futures import ProcessPoolExecutor
import db, label


def _make(serial):
    out = label.build_link(serial, db.url(serial))
    out["image"].save(os.path.join("labels", f"{serial}.png"), dpi=(label.DPI, label.DPI))
    return serial, out["version"]


def save_pdf(path, serials, side=label.SMALL_CM, gap=0.4, margin=1.0):
    """A4 sheets with as many labels as fit, at exact size (stored losslessly),
    each with a thin grey cutting line."""
    import pymupdf
    cm = 72 / 2.54
    cols = int((21.0 - 2 * margin + gap) / (side + gap) + 1e-6)
    rows = int((29.7 - 2 * margin + gap) / (side + gap) + 1e-6)
    x0 = (21.0 - cols * side - (cols - 1) * gap) / 2
    y0 = (29.7 - rows * side - (rows - 1) * gap) / 2
    doc = pymupdf.open()
    for i, s in enumerate(serials):
        k = i % (cols * rows)
        if k == 0:
            page = doc.new_page(width=21.0 * cm, height=29.7 * cm)
        x, y = x0 + (k % cols) * (side + gap), y0 + (k // cols) * (side + gap)
        box = pymupdf.Rect(x * cm, y * cm, (x + side) * cm, (y + side) * cm)
        page.insert_image(box, filename=os.path.join("labels", f"{s}.png"))
        page.draw_rect(box, color=(.8, .8, .8), width=0.3)
    doc.save(path, deflate=True)
    return cols * rows


def pdf_path(serials):
    return os.path.join("labels", f"print_{serials[0]}_to_{serials[-1]}.pdf")


def draw(serials, workers=1, progress=lambda done, total: None):
    """Draw labels whose serials are already reserved, and their PDF. Drawing
    the same serials again gives the same labels. Returns the PDF's path."""
    os.makedirs("labels", exist_ok=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for i, _ in enumerate(ex.map(_make, serials, chunksize=16)):
                progress(i + 1, len(serials))
    else:
        for i, s in enumerate(serials):
            _make(s)
            progress(i + 1, len(serials))
    save_pdf(pdf_path(serials), serials)
    return pdf_path(serials)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("count", type=int, nargs="?", default=1)
    ap.add_argument("--product", required=True, help="short product name or code")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--expiry", default="", help="optional, YYYY-MM-DD")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    a = ap.parse_args()
    if a.expiry and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", a.expiry):
        ap.error("--expiry must be YYYY-MM-DD")
    serials = db.reserve(a.count, a.product, a.batch, a.expiry, url=label.address())
    pdf = draw(serials, a.workers)
    print("created", serials[0], "to", serials[-1])
    print("print this file at 100% / actual size:", pdf)
