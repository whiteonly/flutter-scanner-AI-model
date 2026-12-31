import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'label_server.dart';
import 'scan_page.dart';
import 'settings_page.dart';

/// A default address can be built in:
/// flutter run --dart-define=SERVER=http://192.168.1.5:8765
const _builtIn = String.fromEnvironment('SERVER');

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(MaaCheckApp(prefs: await SharedPreferences.getInstance()));
}

class MaaCheckApp extends StatelessWidget {
  const MaaCheckApp({super.key, required this.prefs});

  final SharedPreferences prefs;

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'MAA label check',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(colorSchemeSeed: const Color(0xFF1A2B4A)),
        home: Home(prefs: prefs),
      );
}

class Home extends StatefulWidget {
  const Home({super.key, required this.prefs});

  final SharedPreferences prefs;

  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  late LabelServer? _server = _from(widget.prefs.getString('server') ?? _builtIn);

  static LabelServer? _from(String text) {
    final u = LabelServer.parseAddress(text);
    return u == null ? null : LabelServer(u);
  }

  Future<void> _save(Uri address) async {
    await widget.prefs.setString('server', '$address');
    if (mounted) setState(() => _server = LabelServer(address));
  }

  Future<void> _openSettings() => Navigator.of(context).push(MaterialPageRoute<void>(
        builder: (page) => SettingsPage(
          address: _server?.address,
          onSave: (u) async {
            await _save(u);
            if (page.mounted) Navigator.of(page).pop();
          },
        ),
      ));

  @override
  Widget build(BuildContext context) => _server == null
      ? SettingsPage(onSave: _save)
      : ScanPage(server: _server!, onSettings: _openSettings);
}
