import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:maa_check/label_server.dart';
import 'package:maa_check/live_check.dart';
import 'package:maa_check/main.dart';
import 'package:maa_check/result_view.dart';
import 'package:shared_preferences/shared_preferences.dart';

const qr = 'HTTP://10.0.0.5:8765/ABCDEFGHIJKLMNOPQRSTUV2';
CheckResult say(String r) => CheckResult(r, r);

LiveCheck script(List<String> answers) {
  var i = 0;
  return LiveCheck((_) async => say(answers[i++]));
}

void main() {
  test('address', () {
    String? p(String s) => LabelServer.parseAddress(s)?.toString();
    expect(p('192.168.1.5'), 'http://192.168.1.5:8765');
    expect(p(' http://192.168.1.5:8765/ '), 'http://192.168.1.5:8765');
    expect(p('https://check.example.com/x'), 'https://check.example.com');
    expect(p(''), null);
    expect(p('hello there'), null);
    expect(p('ftp://1.2.3.4'), null);
  });

  test('only our kind of QR', () {
    expect(LiveCheck.isOurs(qr), true);
    expect(LiveCheck.isOurs('https://example.com/'), false);
    expect(LiveCheck.isOurs('WIFI:S:home;P:secret;;'), false);
  });

  test('label too far away', () {
    List<Offset> square(double s) => [Offset.zero, Offset(s, 0), Offset(s, s), Offset(0, s)];
    expect(LiveCheck.tooFar(square(380)), true);
    expect(LiveCheck.tooFar(square(520)), false);
    expect(LiveCheck.tooFar(const []), false); // this phone gives no corners: do not block
  });

  test('another QR is never sent', () async {
    var sent = 0;
    final l = LiveCheck((_) async {
      sent++;
      return say('GENUINE');
    });
    expect((await l.frame('https://example.com/', [1]))!.result, 'FAKE');
    expect(sent, 0);
  });

  test('live answers', () async {
    expect((await script(['GENUINE']).frame(qr, [1]))!.result, 'GENUINE');
    expect((await script(['OFFLINE']).frame(qr, [1]))!.result, 'OFFLINE');
    final blurry = script(['RETAKE', 'SUSPICIOUS', 'GENUINE']);
    expect(await blurry.frame(qr, [1]), null);
    expect(await blurry.frame(qr, [1]), null);
    expect((await blurry.frame(qr, [1]))!.result, 'GENUINE');
    final bad = script(['SUSPICIOUS', 'RETAKE', 'SUSPICIOUS', 'RETAKE']);
    for (var i = 0; i < 3; i++) {
      expect(await bad.frame(qr, [1]), null);
    }
    expect((await bad.frame(qr, [1]))!.result, 'SUSPICIOUS');
  });

  test('server answers', () async {
    Future<CheckResult> ask(Future<http.Response> Function(http.Request) f) =>
        LabelServer(Uri.parse('http://x:1'), client: MockClient(f)).check([1, 2]);
    final ok = await ask((r) async {
      expect('${r.url}', 'http://x:1/check');
      return http.Response(
          jsonEncode({
            'result': 'GENUINE', 'message': 'm', 'title': 'VALID LABEL', 'serial': 'S', 'product': '', 'notes': ['n'],
          }),
          200);
    });
    expect([ok.title, ok.serial, ok.product], ['VALID LABEL', 'S', null]);
    expect(ok.notes, ['n']);
    expect((await ask((_) async => http.Response('x', 500))).result, 'OFFLINE');
    expect((await ask((_) async => http.Response('<html>', 200))).result, 'OFFLINE');
    expect((await ask((_) async => throw http.ClientException('no'))).result, 'OFFLINE');
  });

  test('a warning is never shown as plain valid', () {
    expect(lookOf(const CheckResult('GENUINE', '', title: 'VALID LABEL', notes: ['EXPIRED'])).$1, 'CHECK CAREFULLY');
    expect(lookOf(const CheckResult('GENUINE', '', title: 'VALID LABEL')).$1, 'VALID LABEL');
  });

  testWidgets('first start asks for the address', (t) async {
    SharedPreferences.setMockInitialValues({});
    await t.pumpWidget(MaaCheckApp(prefs: await SharedPreferences.getInstance()));
    await t.tap(find.text('Test and save'));
    await t.pump();
    expect(find.textContaining('Type an address'), findsOneWidget);
  });

  testWidgets('scan page opens when the address is saved', (t) async {
    SharedPreferences.setMockInitialValues({'server': 'http://10.0.0.5:8765'});
    await t.pumpWidget(MaaCheckApp(prefs: await SharedPreferences.getInstance()));
    await t.pump();
    expect(find.text('Take a picture'), findsOneWidget);
  });

  testWidgets('result page', (t) async {
    var photo = 0;
    await t.pumpWidget(MaterialApp(
      home: Scaffold(
        body: ResultView(
            result: const CheckResult('SUSPICIOUS', 'why', serial: 'MAA-0000000001'),
            onAgain: () {},
            onPhoto: () => photo++),
      ),
    ));
    expect(find.text('SUSPICIOUS'), findsOneWidget);
    await t.tap(find.text('Take a sharp picture'));
    expect(photo, 1);
  });
}
