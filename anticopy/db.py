"""The only state kept: the serial counter, one row per batch (its serial range,
product, batch and expiry) and one row per *scanned* label.
Labels that are never scanned cost nothing. SQLite here; at production scale
the same two tables go into PostgreSQL / Redis / DynamoDB.
"""
import os, re, sqlite3, time

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.db")
PREFIX = "MAA-"
DIGITS = 10                     # MAA-0000000001 ... up to 10 billion labels


def _conn():
    c = sqlite3.connect(PATH, timeout=30, isolation_level=None)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE IF NOT EXISTS counter (name TEXT PRIMARY KEY, value INTEGER)")
    c.execute("""CREATE TABLE IF NOT EXISTS scans (
                   serial TEXT PRIMARY KEY, scans INTEGER, first_seen REAL,
                   last_seen REAL, last_ip TEXT, status TEXT DEFAULT 'ok')""")
    c.execute("""CREATE TABLE IF NOT EXISTS batches (
                   first INTEGER PRIMARY KEY, last INTEGER, product TEXT,
                   batch TEXT, expiry TEXT, ink TEXT DEFAULT 'colour',
                   font TEXT DEFAULT 'consolas',
                   url TEXT DEFAULT '')""")
    have = [r[1] for r in c.execute("PRAGMA table_info(batches)")]
    for col, old in (("ink", "colour"), ("font", "consolas"), ("url", "")):
        if col not in have:                   # database from before this column
            try:
                c.execute(f"ALTER TABLE batches ADD COLUMN {col} TEXT DEFAULT '{old}'")
            except sqlite3.OperationalError:  # another process just added it
                pass
    return c


def ink(serial):
    """'link' (current design), or 'black' / 'colour' (retired designs)."""
    n = int(serial[len(PREFIX):])
    row = _conn().execute("SELECT last, ink FROM batches "
                          "WHERE first <= ? ORDER BY first DESC LIMIT 1", (n,)).fetchone()
    return row[1] if row and n <= row[0] else "colour"


def url(serial):
    """The server address printed in this serial's QR."""
    n = int(serial[len(PREFIX):])
    row = _conn().execute("SELECT last, url FROM batches "
                          "WHERE first <= ? ORDER BY first DESC LIMIT 1", (n,)).fetchone()
    return row[1] if row and n <= row[0] else ""


def font(serial):
    """'tiki' or 'consolas': the font this serial number was printed in."""
    n = int(serial[len(PREFIX):])
    row = _conn().execute("SELECT last, font FROM batches "
                          "WHERE first <= ? ORDER BY first DESC LIMIT 1", (n,)).fetchone()
    return row[1] if row and n <= row[0] else "consolas"


def batches():
    """Every batch of the current design, newest first: (first, last, product, batch, expiry)."""
    return _conn().execute("SELECT first, last, product, batch, expiry FROM batches "
                           "WHERE ink = 'link' ORDER BY first DESC").fetchall()


def details(serial):
    """Product, batch and expiry of a serial, or None if not recorded."""
    n = int(serial[len(PREFIX):])
    row = _conn().execute("SELECT last, product, batch, expiry FROM batches "
                          "WHERE first <= ? ORDER BY first DESC LIMIT 1", (n,)).fetchone()
    return dict(zip(("product", "batch", "expiry"), row[1:])) if row and n <= row[0] else None


def reserve(count, product=None, batch=None, expiry="", ink="link", font="tiki", url=""):
    """Atomically reserve `count` new serial numbers (safe with many
    generators) and record what they are for, once for the whole range."""
    c = _conn()
    c.execute("BEGIN IMMEDIATE")
    row = c.execute("SELECT value FROM counter WHERE name='serial'").fetchone()
    start = (row[0] if row else 0) + 1
    c.execute("INSERT OR REPLACE INTO counter VALUES ('serial', ?)", (start + count - 1,))
    if product is not None:
        c.execute("INSERT INTO batches (first, last, product, batch, expiry, ink, font, url) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                  (start, start + count - 1, product, batch, expiry, ink, font, url))
    c.execute("COMMIT")
    return [f"{PREFIX}{n:0{DIGITS}d}" for n in range(start, start + count)]


def issued(serial):
    """True if this serial number has been handed out by reserve()."""
    m = re.fullmatch(re.escape(PREFIX) + rf"(\d{{{DIGITS}}})", serial)
    if not m:
        return False
    row = _conn().execute("SELECT value FROM counter WHERE name='serial'").fetchone()
    return bool(row) and 1 <= int(m.group(1)) <= row[0]


AGAIN = 600    # the same phone within 10 minutes counts as one scan


def record_scan(serial, ip):
    """Count a scan; returns (scan count, status)."""
    c, now = _conn(), time.time()
    row = c.execute("SELECT scans, status, last_ip, last_seen FROM scans WHERE serial=?", (serial,)).fetchone()
    if row and row[0] and row[2] == ip and now - row[3] < AGAIN:
        return row[:2]
    c.execute("""INSERT INTO scans VALUES (?, 1, ?, ?, ?, 'ok')
                 ON CONFLICT(serial) DO UPDATE SET scans = scans + 1,
                 last_seen = excluded.last_seen, last_ip = excluded.last_ip""",
              (serial, now, now, ip))
    return c.execute("SELECT scans, status FROM scans WHERE serial=?", (serial,)).fetchone()


def set_status(serial, status):
    """Mark a serial e.g. 'blocked' or 'recalled'; the server then rejects it."""
    c = _conn()
    c.execute("INSERT INTO scans VALUES (?, 0, NULL, NULL, NULL, ?) "
              "ON CONFLICT(serial) DO UPDATE SET status = excluded.status", (serial, status))
