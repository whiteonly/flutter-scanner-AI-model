"""Size test sheet: the same label design printed at several sizes on one A4
page, 3 labels per size, each with its own serial. The server measures
everything relative to the QR code, so it reads any size without changes.

Usage: python size_sheet.py          -> labels/size_test_black_label.pdf
"""
import os
import pymupdf
import db, label

SIZES = (2.5, 2.2, 2.0, 1.8, 1.5)      # cm
OUT = "labels/size_test_black_label.pdf"
EACH = 3
cm = 72 / 2.54

os.makedirs("labels", exist_ok=True)
doc = pymupdf.open()
page = doc.new_page(width=21.0 * cm, height=29.7 * cm)
page.insert_text((2 * cm, 1.8 * cm), "Label size test - print at 100% / Actual size", fontsize=12)
y = 2.8
for size in SIZES:
    page.insert_text((2 * cm, (y + size / 2) * cm), f"{size:g} cm", fontsize=12)
    details = ("SIZE TEST", f"{size:g}CM")
    for i, s in enumerate(db.reserve(EACH, *details, url=label.address())):
        png = os.path.join("labels", f"{s}.png")
        label.build_link(s, db.url(s))["image"].save(png, dpi=(label.DPI, label.DPI))
        x = 4.5 + i * 4.5
        box = pymupdf.Rect(x * cm, y * cm, (x + size) * cm, (y + size) * cm)
        page.insert_image(box, filename=png)
        page.draw_rect(box, color=(.8, .8, .8), width=0.3)
        print(f"{size:g} cm  {s}")
    y += size + 1.5
y += 0.5                               # ruler, to check the print scale
page.draw_line((4.5 * cm, y * cm), (14.5 * cm, y * cm), width=0.8)
for k in range(11):
    page.draw_line(((4.5 + k) * cm, y * cm), ((4.5 + k) * cm, (y + 0.3) * cm), width=0.8)
page.insert_text((4.5 * cm, (y + 0.9) * cm), "This line must measure exactly 10 cm", fontsize=10)
doc.save(OUT, deflate=True)
