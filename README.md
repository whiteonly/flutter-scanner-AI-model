# MAA secure QR label

A 2.5 cm label with a QR and a serial number, a server that checks it, and a phone app.

| Folder | What it is |
|---|---|
| `anticopy/` | Label maker, check server (Python) and the FasterViT serial reader |
| `anticopy/ai_data/serial/` | Real photos of serial numbers, cut out for training |
| `maa_check_app/` | Flutter app: live scan or take a picture |

## How a check works

1. The phone sends a picture (a live camera frame or a photo) to the server.
2. The server reads the QR. It holds a serial number and a secret tag only the server can check.
3. The server compares the number **printed** under the QR with the one inside it.
4. The app shows VALID LABEL, CHECK CAREFULLY, SUSPICIOUS, FAKE or DO NOT USE.

The FasterViT reader only writes its answer in the log for now (`SERIAL_AI_ENFORCE = False` in `server.py`).

**Known limit:** a good photocopy of a real label still passes. Only a high number of scans gives it away.

## Run the server

```
pip install -r requirements.txt
cd anticopy
python server.py
```

It prints the phone address. The phone must be on the same Wi-Fi. Make labels with `python label_maker.py`.

## Run the app

```
cd maa_check_app
flutter pub get
flutter run
```

On first start, type the server address. Tests: `flutter test`.

## Not in this repository

- `*.key` and `anticopy/keys/`: the secret keys. Anyone who has them can make valid labels. **Keep your own backup.**
- `labels.db`: the list of issued labels. **Keep your own backup.**
- `labels/` and `uploads/`: printed labels and phone photos.
- `serial_ai.pt`: the trained model. Train it with `fastervit_label_serial.ipynb` on Kaggle and put it in `anticopy/`.

Without the original keys, a new copy makes its own, and labels already printed will show as FAKE.
