# MAA secure QR label

A 2.5 cm label with a QR and a serial number, a server that checks it, a Flutter phone app, and a FasterViT model that reads the serial number.

- [What you need](#what-you-need)
- [Installation](#installation)
- [Daily use](#daily-use)
- [Train the AI model](#train-the-ai-model)
- [How it works](#how-it-works)
- [Problems and fixes](#problems-and-fixes)
- [File reference](#file-reference)
- [Files that are not here](#files-that-are-not-here)

## What you need

| For | Install |
|---|---|
| Server and Label Maker | Windows, Python 3.13 |
| Phone app | Flutter 3.35 or newer, Android SDK, **Java 17 or 21** (not 25) |
| Training the AI | A Kaggle account with GPU |
| Testing | An Android phone (Android 7 or newer) on the same Wi-Fi as the computer |

## Installation

### 1. Download

```
git clone https://github.com/whiteonly/flutter-scanner-AI-model.git
cd flutter-scanner-AI-model
```

### 2. Server

```
pip install -r requirements.txt
cd anticopy
python server.py
```

It prints `Phone address (same Wi-Fi): http://192.168.x.x:8765`. Keep the window open.

The first start makes new secret keys in `anticopy/keys/`. **If you already have printed labels, copy your old
key files and `labels.db` in first**, or those labels will show as FAKE.

The AI model is optional. Without `anticopy/serial_ai.pt` the server still works.

### 3. Phone app

Turn on USB debugging on the phone, connect it, then in a second window:

```
cd maa_check_app
flutter pub get
flutter run
```

To make an APK file instead: `flutter build apk --release`. It is saved in `build/app/outputs/flutter-apk/`.

On first start, type the server address and press **Test and save**.

## Daily use

1. **Make labels:** double-click `anticopy/Label Maker.bat`, or run
   `python generate.py 10 --product "MAA 500ml" --batch B2612`.
2. **Print** the PDF from `anticopy/labels/` at **100% / actual size**, 600 dpi.
3. **Start** `python server.py`.
4. **Scan** with the app. The live camera checks by itself. If it struggles, press **Take a picture**.

| Answer | Meaning |
|---|---|
| VALID LABEL | The QR is ours and the printed number matches it |
| CHECK CAREFULLY | Ours, but expired or scanned very many times |
| SUSPICIOUS | The printed number does not match, or the picture is blurry. Try a sharper picture |
| FAKE / NOT OUR LABEL | The QR was not made with our key |
| DO NOT USE | Recalled, or an old design |
| NO CONNECTION | The phone cannot reach the server |

## Train the AI model

The model reads 37 classes: 0-9, A-Z, and "other" (not our font).

1. Scan printed labels with the app or the web page. The server keeps the photos in `anticopy/uploads/`.
2. Cut out the numbers. The QR gives the right answer, so there is no labelling by hand:
   `python train_serial_ai.py --export uploads`
3. On Kaggle, import `anticopy/fastervit_label_serial.ipynb` and add as **private** datasets:
   the `ai_data/serial` folder, `tiki-tide.regular.otf`, and a folder with many other fonts.
4. Turn on GPU and Internet, then **Run All**.
5. Use the line `REAL test photos` as the accuracy. The other numbers come from computer-made pictures.
6. Put the finished `serial_ai.pt` in `anticopy/` and restart the server.

Photos of labels 195, 196 and 197 are only used for testing, never for learning.

## How it works

1. The phone sends a picture (live camera frame or photo) to the server.
2. The server reads the QR: a web address with a serial number and a secret tag (HMAC) that only the server can check.
3. The server compares the number **printed** under the QR with the one inside it (template check).
4. The app shows the answer.

FasterViT also reads the number, but for now its answer only goes to the log
(`SERIAL_AI_ENFORCE = False` in `server.py`).

**Known limits**

- A good photocopy of a real label still passes. Only a high number of scans gives it away.
- The server address is printed inside the QR. If the computer's address changes, the link from a normal phone
  camera stops working. The app still works after you change its address.
- The server uses plain http and is for testing on your own Wi-Fi, not for the public internet.

## Problems and fixes

| Problem | Fix |
|---|---|
| App: "No label server at ..." | Same Wi-Fi? Server running? Allow Python in Windows Firewall (private networks) |
| Server shows the wrong address | Give it yourself: `python server.py 192.168.1.5` |
| App build fails with only `25.0.x` | Java is too new: `flutter config --jdk-dir "C:\Program Files\Microsoft\jdk-17.0.18.8-hotspot"` (your Java 17 or 21 folder) |
| App says "Move closer" | Fill the white frame with the QR and the number |
| Real label shows SUSPICIOUS | The number is blurry: use **Take a picture** in good light |
| Every label shows FAKE | The keys are not the ones the labels were made with |

## File reference

| File in `anticopy/` | Job |
|---|---|
| `server.py` | Checks labels, shows the web page |
| `label_maker.py`, `generate.py` | Make label PDFs (window / command line) |
| `label.py` | Draws one label |
| `keys.py` | Secret keys and QR codes |
| `db.py` | List of issued labels, scans, recalls |
| `reader.py`, `qrdecode.py` | Read QRs of older designs |
| `serial_ai.py` | FasterViT reader |
| `train_serial_ai.py`, `fastervit_label_serial.ipynb` | Train the reader (PC / Kaggle) |

| File in `maa_check_app/lib/` | Job |
|---|---|
| `scan_page.dart` | Live camera and the "Take a picture" button |
| `live_check.dart` | Picks good live frames: right QR, close enough, up to 4 tries |
| `label_server.dart` | Sends the picture, reads the answer |
| `result_view.dart`, `settings_page.dart`, `main.dart` | Answer page, address page, app start |

App tests: `flutter test`.

## Files that are not here

Left out on purpose. **Keep your own backup of the first two.**

- `*.key` and `anticopy/keys/`: anyone who has these can make valid labels.
- `labels.db`: the list of issued labels.
- `labels/`, `uploads/`: printed labels and phone photos.
- `serial_ai.pt`: the trained model.
