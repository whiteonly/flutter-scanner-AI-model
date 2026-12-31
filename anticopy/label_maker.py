"""MAA Label Maker: a window for making labels (same labels as generate.py).

Double-click "Label Maker.bat", or run:  python label_maker.py
Only use it on the PC that holds the secret keys and labels.db.
"""
import os, queue, re, threading
from datetime import date
import tkinter as tk
from tkinter import messagebox, ttk
from PIL import Image, ImageTk

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
import db, generate, label

MAX = 2000                       # labels per batch
SAMPLE = "MAA-0000000000"        # never issued, so a copy of the preview is always FAKE
NAVY, GREEN, GREY = "#1a2b4a", "#00a894", "#5d6779"


def problem(product, batch, expiry, count, address="http://127.0.0.1"):
    """What is wrong with the form, or None."""
    if not product:
        return "Type the product name."
    if not batch:
        return "Type the batch number."
    if expiry:
        try:
            if len(expiry) != 10 or date.fromisoformat(expiry) < date.today():
                return "The expiry date has already passed." if len(expiry) == 10 else "Write the expiry date like 2027-12-31."
        except ValueError:
            return "Write the expiry date like 2027-12-31."
    if not (count.isascii() and count.isdigit() and 1 <= int(count) <= MAX):
        return f"The number of labels must be from 1 to {MAX}."
    if not re.fullmatch(r"https?://[A-Za-z0-9.-]+(:\d+)?", address) or len(address) > 60:
        return "Write the server address like https://check.example.com, with nothing after it."


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MAA Label Maker")
        self.configure(bg="white")
        self.resizable(False, False)
        self.busy, self.q = False, queue.Queue()
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background="white", foreground=NAVY, font=("Segoe UI", 10))
        st.configure("H.TLabel", font=("Segoe UI Semibold", 17))
        st.configure("Hint.TLabel", foreground=GREY, font=("Segoe UI", 9))
        st.configure("Go.TButton", background=GREEN, foreground="white", font=("Segoe UI Semibold", 11), padding=9, borderwidth=0)
        st.map("Go.TButton", background=[("disabled", "#b9c3cc"), ("active", "#008f7e")])
        st.configure("Treeview", rowheight=24)
        st.configure("Treeview.Heading", font=("Segoe UI Semibold", 9))
        st.configure("Horizontal.TProgressbar", background=GREEN)

        box = ttk.Frame(self, padding=22); box.grid()
        ttk.Label(box, text="Make new labels", style="H.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 10))
        form = ttk.Frame(box); form.grid(row=1, column=0, sticky="nw")
        self.v = {}
        for i, (key, text, hint) in enumerate((
                ("product", "Product name", "For example: MAA 500ml"),
                ("batch", "Batch number", "For example: B2612"),
                ("expiry", "Expiry date (optional)", "Year-month-day, like 2027-12-31"),
                ("count", "How many labels", f"1 to {MAX}. One A4 page holds {self.per_page()}."))):
            self.v[key] = tk.StringVar(value="12" if key == "count" else "")
            ttk.Label(form, text=text).grid(row=i * 3, column=0, sticky="w")
            e = ttk.Entry(form, textvariable=self.v[key], width=36, font=("Segoe UI", 11))
            e.grid(row=i * 3 + 1, column=0, sticky="we", ipady=3)
            e.bind("<Return>", lambda _: self.create())
            ttk.Label(form, text=hint, style="Hint.TLabel").grid(row=i * 3 + 2, column=0, sticky="w", pady=(0, 8))
            if i == 0:
                e.focus()
        self.go = ttk.Button(form, text="Create labels", style="Go.TButton", command=self.create)
        self.go.grid(row=12, column=0, sticky="we", pady=(4, 6))
        self.bar = ttk.Progressbar(form); self.bar.grid(row=13, column=0, sticky="we")

        side = ttk.Frame(box); side.grid(row=1, column=1, padx=(30, 0), sticky="n")
        self.v["address"] = tk.StringVar(value=label.address())
        im = label.build_link(SAMPLE, self.v["address"].get())["image"].resize((290, 290), Image.LANCZOS)
        self.pic = ImageTk.PhotoImage(im)
        tk.Label(side, image=self.pic, bg="white", highlightthickness=1, highlightbackground="#cfd6dd").grid()
        ttk.Label(side, text="Sample only. Real size is 2.5 x 2.5 cm.", style="Hint.TLabel").grid(pady=(6, 8))
        ttk.Label(side, text="Server address inside the QR").grid(sticky="w")
        ttk.Entry(side, textvariable=self.v["address"], font=("Segoe UI", 10)).grid(sticky="we", ipady=2)
        ttk.Label(side, text="Can't be changed after printing. A Wi-Fi address (numbers) is for testing only.",
                  style="Hint.TLabel", wraplength=290).grid(sticky="w")

        self.msg = ttk.Label(box, wraplength=640); self.msg.grid(row=2, column=0, columnspan=2, sticky="w", pady=(12, 0))
        ttk.Separator(box).grid(row=3, column=0, columnspan=2, sticky="we", pady=14)
        ttk.Label(box, text="Labels already made", font=("Segoe UI Semibold", 12)).grid(row=4, column=0, sticky="w")
        cols = (("serials", "Serial numbers", 285), ("n", "Labels", 60), ("product", "Product", 160), ("batch", "Batch", 90), ("expiry", "Expiry", 90))
        table = ttk.Frame(box); table.grid(row=5, column=0, columnspan=2, sticky="we", pady=8)
        self.tree = ttk.Treeview(table, columns=[c[0] for c in cols], show="headings", height=6, selectmode="browse")
        for c, t, w in cols:
            self.tree.heading(c, text=t, anchor="w"); self.tree.column(c, width=w, anchor="w")
        bar = ttk.Scrollbar(table, command=self.tree.yview); self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(side="left", fill="x", expand=True); bar.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", lambda e: self.tree.identify_row(e.y) and self.open_selected())
        ttk.Button(box, text="Open PDF to print", command=self.open_selected).grid(row=6, column=0, sticky="w")
        self.refresh()
        self.say("Print the PDF at 100% / Actual size, or the labels will be the wrong size.")
        self.protocol("WM_DELETE_WINDOW", self.close)

    @staticmethod
    def per_page():
        return int((21.0 - 2 + .4) / (label.SMALL_CM + .4) + 1e-6) * int((29.7 - 2 + .4) / (label.SMALL_CM + .4) + 1e-6)

    def say(self, text, bad=False):
        self.msg.configure(text=text, foreground="#c0392b" if bad else NAVY)

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for first, last, product, batch, expiry in db.batches():
            name = lambda n: f"{db.PREFIX}{n:0{db.DIGITS}d}"
            self.tree.insert("", "end", iid=f"{first}-{last}", values=(
                f"{name(first)} to {last:0{db.DIGITS}d}", last - first + 1, product, batch, expiry or "-"))

    def create(self):
        if self.busy:
            return
        product, batch, expiry, count, address = (self.v[k].get().strip() for k in ("product", "batch", "expiry", "count", "address"))
        address = address.rstrip("/").lower()
        wrong = problem(product, batch, expiry, count, address)
        if wrong:
            return self.say(wrong, bad=True)
        text = f"Make {int(count)} new labels?\n\nProduct: {product}\nBatch: {batch}\nExpiry: {expiry or 'none'}\nServer address: {address}\n\nThese details can't be changed in this app later."
        if any((p, b) == (product, batch) for _, _, p, b, _ in db.batches()):
            text += "\n\nNote: this product and batch already has labels. This adds more."
        if messagebox.askyesno("Create labels", text, parent=self):
            self.start(lambda: db.reserve(int(count), product, batch, expiry, url=address))

    def open_selected(self):
        if self.busy:
            return
        if not self.tree.selection():
            return self.say("Click a row in the list first.", bad=True)
        first, last = map(int, self.tree.selection()[0].split("-"))
        serials = [f"{db.PREFIX}{n:0{db.DIGITS}d}" for n in range(first, last + 1)]
        path = generate.pdf_path(serials)
        if os.path.exists(path):
            self.show(path)
        else:                                     # not made yet, or deleted: draw the same labels again
            self.start(lambda: serials)

    def show(self, path):
        try:
            os.startfile(os.path.abspath(path))
            self.say(f"Opened {os.path.basename(path)}. Print it at 100% / Actual size.")
        except OSError:
            self.say(f"The PDF is ready, but no program opened it: {os.path.abspath(path)}", bad=True)

    # Drawing runs beside the window, so the window doesn't freeze.
    def start(self, get_serials):
        self.busy = True
        self.go.state(["disabled"]); self.bar["value"] = 0
        self.say("Making labels...")

        def work():
            try:
                serials = get_serials()
                self.q.put(("done", generate.draw(serials, progress=lambda i, n: self.q.put(("step", i, n)))))
            except Exception as e:
                self.q.put(("error", str(e)))
        threading.Thread(target=work, daemon=True).start()
        self.after(100, self.poll)

    def poll(self):
        while not self.q.empty():
            what, *x = self.q.get()
            if what == "step":
                self.bar.configure(maximum=x[1], value=x[0])
                self.say(f"Making labels... {x[0]} of {x[1]}")
                continue
            self.busy = False
            self.go.state(["!disabled"]); self.refresh()
            if what == "done":
                return self.show(x[0])
            return self.say(f"Something went wrong: {x[0]}. If the batch is in the list below, click it and press Open PDF to try again.", bad=True)
        self.after(100, self.poll)

    def close(self):
        if not self.busy or messagebox.askyesno("Still working", "Labels are still being made. Close anyway?\nYou can finish them later from the list.", parent=self):
            self.destroy()


if __name__ == "__main__":
    try:                                          # sharp text on high-resolution screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().mainloop()
