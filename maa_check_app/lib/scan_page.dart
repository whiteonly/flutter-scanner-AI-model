import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

import 'label_server.dart';
import 'live_check.dart';
import 'result_view.dart';

/// Live scan, with a button to take a full-quality picture instead.
class ScanPage extends StatefulWidget {
  const ScanPage({super.key, required this.server, required this.onSettings});

  final LabelServer server;
  final Future<void> Function() onSettings;

  @override
  State<ScanPage> createState() => _ScanPageState();
}

class _ScanPageState extends State<ScanPage> with WidgetsBindingObserver {
  // returnImage: every detection also carries the camera frame it came from.
  final _camera = MobileScannerController(
    formats: const [BarcodeFormat.qrCode],
    returnImage: true,
    cameraResolution: const Size(1920, 1080),
    detectionTimeoutMs: 500,
  );
  late LiveCheck _live = _newLive();
  CheckResult? _result;
  bool _checking = false;
  bool _far = false;
  bool _wantCamera = true; // false while a result, the camera app or settings is open
  int _round = 0; // answers from before a restart are ignored

  LiveCheck _newLive() => LiveCheck((jpeg) => widget.server.check(jpeg));

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    if (defaultTargetPlatform == TargetPlatform.android) unawaited(_recoverPicture());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_camera.dispose());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (!_camera.value.hasCameraPermission) return; // the permission question is open
    if (state == AppLifecycleState.resumed && _wantCamera) unawaited(_startCamera());
    if (state == AppLifecycleState.inactive) unawaited(_camera.stop());
  }

  Future<void> _startCamera() async {
    _wantCamera = true;
    try {
      await _camera.start();
    } on MobileScannerException {
      // Already starting. Real camera errors are shown by errorBuilder.
    }
  }

  Future<void> _stopCamera() {
    _wantCamera = false;
    return _camera.stop();
  }

  /// Android may close the app while its camera app is open; get that picture.
  Future<void> _recoverPicture() async {
    try {
      final lost = await ImagePicker().retrieveLostData();
      if (lost.file != null && mounted) {
        await _stopCamera();
        await _checkPicture(lost.file!);
      }
    } catch (_) {
      // Nothing to recover.
    }
  }

  Future<void> _onDetect(BarcodeCapture c) async {
    final jpeg = c.image;
    final code = c.barcodes.firstOrNull;
    final qr = code?.rawValue;
    if (!_wantCamera || _checking || _live.busy || jpeg == null || qr == null) return;
    final far = LiveCheck.isOurs(qr) && LiveCheck.tooFar(code!.corners);
    if (far != _far) setState(() => _far = far);
    if (far) return;
    final round = _round;
    setState(() => _checking = true);
    final r = await _live.frame(qr, jpeg);
    if (!mounted || round != _round) return;
    if (r != null) {
      await _show(r);
    } else {
      setState(() => _checking = false);
    }
  }

  Future<void> _show(CheckResult r) {
    setState(() {
      _checking = false;
      _result = r;
    });
    return _stopCamera();
  }

  Future<void> _again() {
    _round++;
    _live = _newLive();
    setState(() {
      _checking = false;
      _result = null;
    });
    return _startCamera();
  }

  Future<void> _takePicture() async {
    _round++; // drop any live answer still on its way
    setState(() => _checking = false);
    await _stopCamera(); // two apps cannot use the camera at once
    XFile? photo;
    try {
      photo = await ImagePicker()
          .pickImage(source: ImageSource.camera, maxWidth: 3000, maxHeight: 3000, imageQuality: 92);
    } catch (_) {
      if (mounted) {
        await _show(const CheckResult(
            'RETAKE', 'The camera could not be opened. Allow camera use for this app in the phone settings.'));
      }
      return;
    }
    if (!mounted) return;
    if (photo == null) return _again();
    await _checkPicture(photo);
  }

  Future<void> _checkPicture(XFile photo) async {
    final round = ++_round;
    setState(() {
      _result = null;
      _checking = true;
    });
    final r = await widget.server.check(await photo.readAsBytes());
    if (mounted && round == _round) await _show(r);
  }

  Future<void> _settings() async {
    _round++;
    await _stopCamera();
    await widget.onSettings();
    if (mounted) await _again();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('MAA label check'), actions: [
        if (_result == null)
          IconButton(onPressed: _camera.toggleTorch, icon: const Icon(Icons.flashlight_on), tooltip: 'Light'),
        IconButton(onPressed: _settings, icon: const Icon(Icons.settings), tooltip: 'Server address'),
      ]),
      // The camera view stays in place under the result, so it is set up only once.
      body: Stack(fit: StackFit.expand, children: [
        _liveView(context),
        if (_result != null)
          ColoredBox(
            color: Theme.of(context).colorScheme.surface,
            child: ResultView(result: _result!, onAgain: _again, onPhoto: _takePicture),
          ),
      ]),
    );
  }

  Widget _liveView(BuildContext context) => Column(children: [
        Expanded(
          child: Stack(fit: StackFit.expand, children: [
            MobileScanner(
              controller: _camera,
              onDetect: _onDetect,
              tapToFocus: true,
              errorBuilder: (_, e) => Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Text(
                    e.errorCode == MobileScannerErrorCode.permissionDenied
                        ? 'Allow camera use for this app in the phone settings.'
                        : 'The live camera is not working. Use "Take a picture".',
                    textAlign: TextAlign.center,
                  ),
                ),
              ),
            ),
            IgnorePointer(
              child: Center(
                child: FractionallySizedBox(
                  widthFactor: 0.7,
                  child: AspectRatio(
                    aspectRatio: 0.85, // the QR and the number under it
                    child: DecoratedBox(
                      decoration: BoxDecoration(
                        border: Border.all(color: Colors.white, width: 3),
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ]),
        ),
        if (_checking) const LinearProgressIndicator(),
        SafeArea(
          top: false,
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(children: [
              Text(
                  _checking
                      ? 'Checking, hold still...'
                      : _far
                          ? 'Move closer'
                          : 'Fill the frame with the QR and the number under it',
                  textAlign: TextAlign.center, style: Theme.of(context).textTheme.titleMedium),
              const SizedBox(height: 12),
              FilledButton.icon(
                  onPressed: _takePicture, icon: const Icon(Icons.photo_camera), label: const Text('Take a picture')),
            ]),
          ),
        ),
      ]);
}
