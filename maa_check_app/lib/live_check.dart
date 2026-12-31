import 'dart:ui';

import 'label_server.dart';

/// Turns the stream of live camera frames into one answer.
///
/// One moving frame can be blurry, so a "retake" or "suspicious" answer is
/// tried again with new frames of the same label before it is shown.
class LiveCheck {
  LiveCheck(this._check, {this.maxTries = 4});

  final Future<CheckResult> Function(List<int> jpeg) _check;
  final int maxTries;

  /// Our QR: a web address ending in the 23-character code.
  static final _ours = RegExp(r'^HTTPS?://[^/\s]+/[A-Z2-7]{23}$', caseSensitive: false);
  static bool isOurs(String qr) => _ours.hasMatch(qr);

  /// QR width in camera pixels. Tested with real photos: at 520 every good label
  /// passed, at 380 one in three was wrongly called suspicious.
  static const minQrWidth = 480.0;

  /// The printed number is too small to judge in this frame.
  static bool tooFar(List<Offset> corners) =>
      corners.length == 4 &&
      [for (var i = 0; i < 4; i++) (corners[(i + 1) % 4] - corners[i]).distance].reduce((a, b) => a + b) / 4 < minQrWidth;

  bool _busy = false;
  String? _code;
  int _tries = 0;
  CheckResult? _soFar;

  bool get busy => _busy;

  /// Give it every frame that has a QR. Returns null while it is still looking.
  Future<CheckResult?> frame(String qr, List<int> jpeg) async {
    if (_busy) return null;
    if (!isOurs(qr)) {
      return const CheckResult('FAKE', 'This QR is not one of our labels.', title: 'NOT OUR LABEL');
    }
    if (qr != _code) {
      _code = qr;
      _tries = 0;
      _soFar = null;
    }
    _busy = true;
    try {
      final r = await _check(jpeg);
      _tries++;
      if (!r.worthAnotherTry) return r;
      if (r.result == 'SUSPICIOUS' || _soFar == null) _soFar = r; // stronger than "retake"
      return _tries >= maxTries ? _soFar : null;
    } finally {
      _busy = false;
    }
  }
}
