"""Build offline.html: one self-contained file (QR reader + Ed25519 checker +
your PUBLIC keys, one per key ID). Save it on a phone and open it offline.

Run again whenever a new key ID is added.  Usage: python build_offline.py
"""
import json
import keys

pubs = {str(k): v.hex() for k, v in keys.public_keys().items()}
page = open("offline_template.html", encoding="utf-8").read()
page = (page.replace("__PUBKEYS__", json.dumps(pubs))
            .replace("__FORMAT__", keys.FORMAT.decode())
            .replace("__JSQR__", open("vendor/jsQR.min.js", encoding="utf-8").read())
            .replace("__NACL__", open("vendor/nacl-fast.min.js", encoding="utf-8").read()))
open("offline.html", "w", encoding="utf-8").write(page)
print("wrote offline.html with public keys", pubs)
