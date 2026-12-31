"""Decodes a QR code from its grid of squares when some squares are known to be
hidden (our logo and anti-copy pattern). Ordinary readers don't know which
squares are hidden and must find those errors themselves, which costs twice as
much error correction as being told where they are.

High error correction (level H) only, as used on our labels.
"""
from functools import lru_cache
import numpy as np
from qrcode.base import rs_blocks
from qrcode.constants import ERROR_CORRECT_H
from qrcode.util import BCH_type_info, mask_func, pattern_position

# --- arithmetic in GF(256), as defined for QR codes -------------------------
EXP, LOG = [0] * 512, [0] * 256
_x = 1
for _i in range(255):
    EXP[_i], LOG[_x] = _x, _i
    _x = (_x << 1) ^ (0x11D if _x & 0x80 else 0)
for _i in range(255, 512):
    EXP[_i] = EXP[_i - 255]


def _mul(a, b):
    return EXP[LOG[a] + LOG[b]] if a and b else 0


def _pmul(p, q):                           # polynomials, lowest power first
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                out[i + j] ^= _mul(a, b)
    return out


def _peval(p, x):
    y = 0
    for c in reversed(p):
        y = _mul(y, x) ^ c
    return y


def rs_correct(block, ec, erased):
    """Repair one block (list of bytes). `erased`: positions known to be bad.
    Returns the repaired block or None. Fixes errors + erasures while
    2 * errors + erasures <= ec."""
    n = len(block)
    if len(erased) > ec:
        return None
    syndromes = lambda b: [_peval(b[::-1], EXP[i]) for i in range(ec)]
    S = syndromes(block)
    if not any(S):
        return block
    known = [1]                            # locator of the erased positions
    for p in erased:
        known = _pmul(known, [1, EXP[n - 1 - p]])
    # Berlekamp-Massey, started from the erasures.
    C, B, L, e = known[:], known[:], len(erased), len(erased)
    for r in range(e, ec):
        d = 0
        for i in range(min(len(C), r + 1)):
            d ^= _mul(C[i], S[r - i])
        B = [0] + B
        if d:
            T = [(C[i] if i < len(C) else 0) ^ _mul(d, B[i] if i < len(B) else 0)
                 for i in range(max(len(C), len(B)))]
            if 2 * L <= r + e:
                inv = EXP[255 - LOG[d]]
                B, L = [_mul(c, inv) for c in C], r + 1 + e - L
            C = T
    while C and C[-1] == 0:
        C.pop()
    bad = [p for p in range(n) if _peval(C, EXP[(255 - (n - 1 - p)) % 255]) == 0]
    if len(bad) != len(C) - 1:
        return None
    omega = _pmul(S, C)[:ec]
    out = block[:]
    for p in bad:                          # Forney's formula
        X = EXP[n - 1 - p]; Xi = EXP[255 - LOG[X]]
        slope = 0
        for i in range(1, len(C), 2):
            slope ^= _mul(C[i], EXP[(LOG[Xi] * (i - 1)) % 255])
        if slope == 0:
            return None
        top = _mul(X, _peval(omega, Xi))
        out[p] ^= _mul(top, EXP[255 - LOG[slope]])
    return out if not any(syndromes(out)) else None


# --- where each byte sits in the grid ----------------------------------------
@lru_cache(maxsize=None)
def _layout(version):
    """Row and column of every data bit, in reading order."""
    n = 17 + 4 * version
    fixed = np.zeros((n, n), bool)
    fixed[:9, :9] = fixed[:9, -8:] = fixed[-8:, :9] = True
    fixed[6, :] = fixed[:, 6] = True
    pos = pattern_position(version)
    for r in pos:
        for c in pos:
            if not ((r < 9 and c < 9) or (r < 9 and c > n - 10) or (r > n - 10 and c < 9)):
                fixed[r - 2:r + 3, c - 2:c + 3] = True
    if version >= 7:
        fixed[:6, -11:-8] = fixed[-11:-8, :6] = True
    rows, cols, up, c = [], [], True, n - 1
    while c > 0:
        if c == 6:
            c -= 1
        for r in (range(n - 1, -1, -1) if up else range(n)):
            for k in (c, c - 1):
                if not fixed[r, k]:
                    rows.append(r); cols.append(k)
        up, c = not up, c - 2
    return np.array(rows), np.array(cols)


def _mask_numbers(grid):
    """Mask patterns in order of how well the format squares match them."""
    n = len(grid)
    a = [(i if i < 6 else i + 1 if i < 8 else n - 15 + i, 8) for i in range(15)]
    b = [(8, n - i - 1 if i < 8 else 15 - i if i < 9 else 14 - i) for i in range(15)]
    seen = [[int(grid[p]) for p in s] for s in (a, b)]
    def misses(m):
        want = BCH_type_info((ERROR_CORRECT_H << 3) | m)
        return sum(s[i] != (want >> i) & 1 for s in seen for i in range(15))
    return sorted(range(8), key=misses)


ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


def _text(data, version):
    bits = "".join(f"{b:08b}" for b in data)
    at, out = 0, ""

    def take(k):
        nonlocal at
        v = int(bits[at:at + k] or "0", 2); at += k
        return v
    size = {1: (10, 12, 14), 2: (9, 11, 13), 4: (8, 16, 16)}
    while at + 4 <= len(bits):
        mode = take(4)
        if mode not in size:
            break
        n = take(size[mode][0 if version < 10 else 1 if version < 27 else 2])
        if mode == 1:
            while n > 0:
                k = min(n, 3); out += str(take((0, 4, 7, 10)[k])).zfill(k); n -= k
        elif mode == 2:
            while n > 1:
                v = take(11)
                if v >= 45 * 45:
                    return ""
                out += ALNUM[v // 45] + ALNUM[v % 45]; n -= 2
            if n:
                v = take(6)
                if v >= 45:
                    return ""
                out += ALNUM[v]
        else:
            out += bytes(take(8) for _ in range(n)).decode("latin-1")
    return out


def decode(grid, hidden, doubt=None):
    """grid: True = dark square. hidden: True = covered square. doubt: how
    unsure we are of each square's colour (higher = less sure). Returns text or ""."""
    version = (len(grid) - 17) // 4
    rows, cols = _layout(version)
    blocks = rs_blocks(version, ERROR_CORRECT_H)
    total = sum(b.total_count for b in blocks)
    rows, cols = rows[:total * 8], cols[:total * 8]
    lost = hidden[rows, cols].reshape(-1, 8).any(1)
    unsure = (np.zeros(total) if doubt is None else doubt[rows, cols].reshape(-1, 8).max(1))
    # Which byte of which block each position holds (blocks are interleaved).
    order = [(b, i) for i in range(max(x.data_count for x in blocks))
             for b, x in enumerate(blocks) if i < x.data_count]
    order += [(b, x.data_count + i) for i in range(max(x.total_count - x.data_count for x in blocks))
              for b, x in enumerate(blocks) if i < x.total_count - x.data_count]
    for mask in _mask_numbers(grid)[:2]:
        f = mask_func(mask)
        flip = np.array([f(int(r), int(c)) for r, c in zip(rows, cols)])
        raw = np.packbits((grid[rows, cols] ^ flip).astype(np.uint8))
        words = [[0] * x.total_count for x in blocks]
        gone = [[] for _ in blocks]
        weak = [[] for _ in blocks]
        for k, (b, i) in enumerate(order):
            words[b][i] = int(raw[k])
            (gone[b] if lost[k] else weak[b]).append((unsure[k], i))
        data = []
        for b, x in enumerate(blocks):
            ec = x.total_count - x.data_count
            base = [i for _, i in gone[b]]
            extra = [i for _, i in sorted(weak[b], reverse=True)]
            # Also try treating the least certain bytes as unreadable.
            fixed = None
            for add in (0, 2, 4, 6, 8, 10):
                if len(base) + add > ec - 4 and add:
                    break
                fixed = rs_correct(words[b], ec, base + extra[:add])
                if fixed:
                    break
            if not fixed:
                break
            data += fixed[:x.data_count]
        else:
            return _text(data, version)
    return ""
