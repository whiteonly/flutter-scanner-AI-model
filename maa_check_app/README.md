# MAA Check (Flutter)

Live scan, or take a picture, then ask the label server. Run `server.py` first.

| File | Job |
|---|---|
| `lib/main.dart` | Starts the app, remembers the server address |
| `lib/settings_page.dart` | Type and test the server address |
| `lib/scan_page.dart` | Live camera and the "Take a picture" button |
| `lib/live_check.dart` | Picks good live frames: right QR, close enough, up to 4 tries |
| `lib/label_server.dart` | Sends the picture, reads the answer |
| `lib/result_view.dart` | Shows the answer |

Packages: `mobile_scanner` (live), `image_picker` (picture), `http`, `shared_preferences`.

```
flutter pub get
flutter test
flutter run
```

The build needs Java 17 or 21, not 25. If it fails with only `25.0.x` as the error, point Flutter to the
older one: `flutter config --jdk-dir "C:\Program Files\Microsoft\jdk-17.0.18.8-hotspot"`

Before real use: put the server on https, remove `usesCleartextTraffic` from
`android/app/src/main/AndroidManifest.xml`, and sign the app with your own key.
