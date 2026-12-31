import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

/// What the server said about one picture.
class CheckResult {
  const CheckResult(this.result, this.message,
      {this.title, this.serial, this.product, this.batch, this.expiry, this.notes = const []});

  /// GENUINE, SUSPICIOUS, FAKE, RECALLED or RETAKE (from the server),
  /// or OFFLINE (this phone could not reach the server).
  final String result;
  final String message;
  final String? title, serial, product, batch, expiry;
  final List<String> notes;

  /// Another picture could change these answers (blur, glare, bad angle).
  bool get worthAnotherTry => result == 'RETAKE' || result == 'SUSPICIOUS';

  factory CheckResult.fromJson(Map<String, dynamic> j) {
    String? text(String k) => (j[k] is String && (j[k] as String).isNotEmpty) ? j[k] as String : null;
    return CheckResult(
      text('result') ?? 'RETAKE',
      text('message') ?? 'The server gave no answer. Try again.',
      title: text('title'),
      serial: text('serial'),
      product: text('product'),
      batch: text('batch'),
      expiry: text('expiry'),
      notes: [for (final n in (j['notes'] as List? ?? const [])) '$n'],
    );
  }
}

/// Talks to server.py. Pictures only ever go to the address set in the app,
/// never to the address inside a QR: a fake label could point anywhere.
class LabelServer {
  LabelServer(this.address, {http.Client? client}) : _client = client ?? http.Client();

  final Uri address;
  final http.Client _client;

  /// "192.168.1.5" -> http://192.168.1.5:8765. Null if it is not an address.
  static Uri? parseAddress(String text) {
    var t = text.trim();
    if (t.isEmpty || t.contains(' ')) return null;
    final plain = !t.contains('://');
    if (plain) t = 'http://$t';
    final u = Uri.tryParse(t);
    if (u == null || u.host.isEmpty || !(u.isScheme('http') || u.isScheme('https'))) return null;
    return Uri(scheme: u.scheme, host: u.host, port: u.hasPort ? u.port : (plain ? 8765 : null));
  }

  Future<bool> isUp() async {
    try {
      final r = await _client.get(address.replace(path: '/ping')).timeout(const Duration(seconds: 5));
      return r.statusCode == 200 && r.body == 'ok';
    } catch (_) {
      return false;
    }
  }

  Future<CheckResult> check(List<int> jpeg) async {
    try {
      final req = http.MultipartRequest('POST', address.replace(path: '/check'))
        ..files.add(http.MultipartFile.fromBytes('photo', jpeg, filename: 'label.jpg'));
      final r = await Future(() async => http.Response.fromStream(await _client.send(req)))
          .timeout(const Duration(seconds: 40));
      if (r.statusCode != 200) {
        return CheckResult('OFFLINE', 'The server had a problem (${r.statusCode}). Try again.');
      }
      return CheckResult.fromJson(jsonDecode(r.body) as Map<String, dynamic>);
    } on TimeoutException {
      return const CheckResult('OFFLINE', 'The server took too long. Try again.');
    } on FormatException {
      return const CheckResult('OFFLINE', 'This address is not the label server.');
    } catch (_) {
      return const CheckResult(
          'OFFLINE', 'Cannot reach the server. Is it running, and is this phone on the same Wi-Fi?');
    }
  }
}
