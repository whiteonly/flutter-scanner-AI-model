"""Keys and label payload format, shared by generate.py, label.py and server.py.

Keys live in keys/ and are numbered (key ID 1, 2, ...). Every label records
the key ID that made it, so new keys can be introduced (per year, per factory,
after a leak) while old labels keep working.

  keys/secret_<id>.key   master secret (server only). Derives:
                           - the AES-256-GCM key for layer A
                           - the nonce key (nonce = HMAC(serial fields))
                           - the pattern key (anti-copy pattern = HMAC(serial))
  keys/signing_<id>.key  Ed25519 private key: makes labels. Never share.
  public key             Ed25519 public key: checks layer B, safe to publish.

In production these secrets belong in an HSM / cloud key service, not files.

Payload fields (bound together, so a label can't be moved to another product):
  serial | product | batch | expiry   (expiry may be empty)
Small labels carry only the serial number, as 5 bytes; product, batch and
expiry are looked up in the database. The length (5) tells the two apart.

Layer A (cyan)   = base32( kid1 || nonce12 || AES-GCM(fields) || tag16 )
Layer B (orange) = base32( kid1 || len1 || fields || Ed25519 signature64 )

Nonce: derived from the fields (which contain the unique serial) instead of
random. Random 96-bit nonces are only safe for ~4 billion messages per key;
a nonce derived from a unique serial never repeats, however many labels.
"""
import base64, glob, hashlib, hmac, os, re, secrets
import db
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_DIR = os.path.join(HERE, "keys")
FORMAT = b"MAA-label-v2"       # format tag, bound into both layers
CURRENT_KID = 1                # key ID used for new labels


def _secret(name):
    os.makedirs(KEY_DIR, exist_ok=True)
    path = os.path.join(KEY_DIR, name)
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    return bytes.fromhex(open(path).read().strip())


class KeySet:
    def __init__(self, kid):
        self.kid = kid
        master = _secret(f"secret_{kid}.key")
        sub = lambda label: hmac.new(master, label, hashlib.sha256).digest()
        self.enc = sub(b"layer-A AES-GCM key")
        self.nonce = sub(b"layer-A nonce key")
        self.pattern = sub(b"anti-copy pattern key")
        self.link = sub(b"link code key")
        self.signer = Ed25519PrivateKey.from_private_bytes(_secret(f"signing_{kid}.key"))
        self.public = self.signer.public_key().public_bytes_raw()


_cache = {}


def create_key(kid):
    """Create key ID `kid` (master secret + signing key). Then set CURRENT_KID
    to it for new labels and rebuild offline.html. Old key IDs stay valid."""
    assert 1 <= kid <= 255
    if os.path.exists(os.path.join(KEY_DIR, f"secret_{kid}.key")):
        raise FileExistsError(f"key ID {kid} already exists")
    _secret(f"secret_{kid}.key")
    _secret(f"signing_{kid}.key")
    return keyset(kid).public


def keyset(kid=CURRENT_KID):
    if kid not in _cache:
        if kid != CURRENT_KID and not os.path.exists(os.path.join(KEY_DIR, f"secret_{kid}.key")):
            raise KeyError(f"unknown key ID {kid}")
        _cache[kid] = KeySet(kid)
    return _cache[kid]


def public_keys():
    """{key ID: public key} for every key on disk (for the offline checker)."""
    kids = {int(m.group(1)) for p in glob.glob(os.path.join(KEY_DIR, "signing_*.key"))
            if (m := re.search(r"signing_(\d+)\.key$", p))} | {CURRENT_KID}
    return {k: keyset(k).public for k in sorted(kids)}


def _b32(raw: bytes) -> str:
    return base64.b32encode(raw).decode().rstrip("=")


def _unb32(text: str) -> bytes:
    t = text.strip().upper()
    return base64.b32decode(t + "=" * (-len(t) % 8))


def pack(serial, product, batch, expiry=""):
    for v in (serial, product, batch, expiry):
        assert "|" not in v, "fields may not contain |"
    return f"{serial}|{product}|{batch}|{expiry}".encode()


def pack_small(serial) -> bytes:
    """Serial number only, in 5 bytes (enough for all 10-digit serials)."""
    assert re.fullmatch(re.escape(db.PREFIX) + rf"\d{{{db.DIGITS}}}", serial), "bad serial"
    return int(serial[len(db.PREFIX):]).to_bytes(5, "big")


def unpack(raw: bytes) -> dict:
    if len(raw) == 5:                       # small label: details are in the database
        return {"serial": f"{db.PREFIX}{int.from_bytes(raw, 'big'):0{db.DIGITS}d}",
                "product": None, "batch": None, "expiry": None}
    s, p, b, e = raw.decode().split("|")
    return {"serial": s, "product": p, "batch": b, "expiry": e}


# --- Layer A: AES-256-GCM (confidential + tamper-proof, server only) ---------
def encrypt_layer_a(fields: bytes, kid=CURRENT_KID) -> str:
    ks = keyset(kid)
    nonce = hmac.new(ks.nonce, fields, hashlib.sha256).digest()[:12]
    aad = FORMAT + bytes([kid])
    return _b32(bytes([kid]) + nonce + AESGCM(ks.enc).encrypt(nonce, fields, aad))


def decrypt_layer_a(text: str):
    """Returns (fields, key ID), or (None, None) if not made with our keys."""
    try:
        raw = _unb32(text)
        kid, nonce, ct = raw[0], raw[1:13], raw[13:]
        fields = AESGCM(keyset(kid).enc).decrypt(nonce, ct, FORMAT + bytes([kid]))
        return fields, kid
    except Exception:
        return None, None


# --- Layer B: Ed25519 (public verification, works offline) -------------------
def sign_layer_b(fields: bytes, kid=CURRENT_KID) -> str:
    assert len(fields) < 256, "fields too long"
    sig = keyset(kid).signer.sign(FORMAT + bytes([kid]) + fields)   # deterministic
    return _b32(bytes([kid, len(fields)]) + fields + sig)


def verify_layer_b(text: str):
    """Returns (fields, key ID), or (None, None) if the signature is invalid."""
    try:
        raw = _unb32(text)
        kid, n = raw[0], raw[1]
        fields, sig = raw[2:2 + n], raw[2 + n:]
        Ed25519PublicKey.from_public_bytes(keyset(kid).public).verify(
            sig, FORMAT + bytes([kid]) + fields)
        return fields, kid
    except Exception:
        return None, None


# --- Link labels: the QR holds <server address>/<code> --------------------------
# code = base32( kid1 || serial5 || HMAC tag8 ). Only the server can make or
# check the tag, so nobody can guess the link of another serial number.
CODE_LEN = 23


def link_code(serial, kid=CURRENT_KID) -> str:
    body = bytes([kid]) + pack_small(serial)
    return _b32(body + hmac.new(keyset(kid).link, FORMAT + body, hashlib.sha256).digest()[:8])


def read_link_code(code: str):
    """The serial, or None if we did not make this code."""
    try:
        raw = _unb32(code)
        serial = unpack(raw[1:6])["serial"]
        return serial if hmac.compare_digest(link_code(serial, raw[0]), code.upper()) else None
    except Exception:
        return None


# --- Anti-copy pattern: recreated from the serial, never stored --------------
def pattern_seed(serial: str, kid=CURRENT_KID) -> int:
    d = hmac.new(keyset(kid).pattern, serial.encode(), hashlib.sha256).digest()
    return int.from_bytes(d[:16], "big")


if __name__ == "__main__":
    # python keys.py new 2   -> create key ID 2
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "new":
        print("created key ID", sys.argv[2], "public key", create_key(int(sys.argv[2])).hex())
    else:
        print({k: v.hex() for k, v in public_keys().items()})
