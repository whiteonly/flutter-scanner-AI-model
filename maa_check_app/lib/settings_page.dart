import 'package:flutter/material.dart';

import 'label_server.dart';

class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key, this.address, required this.onSave});

  final Uri? address;
  final Future<void> Function(Uri) onSave;

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  late final _text = TextEditingController(text: widget.address?.toString() ?? '');
  String? _error;
  bool _testing = false;

  @override
  void dispose() {
    _text.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    final u = LabelServer.parseAddress(_text.text);
    if (u == null) {
      setState(() => _error = 'Type an address like 192.168.1.5');
      return;
    }
    setState(() {
      _error = null;
      _testing = true;
    });
    final up = await LabelServer(u).isUp();
    if (!mounted) return;
    setState(() => _testing = false);
    if (up) {
      await widget.onSave(u);
    } else {
      setState(() => _error = 'No label server at $u. Is it running, and is this phone on the same Wi-Fi?');
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Server address')),
        body: ListView(padding: const EdgeInsets.all(20), children: [
          const Text('Start server.py on the computer. It prints "Phone address". Type that address here.'),
          const SizedBox(height: 16),
          TextField(
            controller: _text,
            keyboardType: TextInputType.url,
            autocorrect: false,
            onSubmitted: (_) => _save(),
            decoration: InputDecoration(
              border: const OutlineInputBorder(),
              labelText: 'Address',
              hintText: '192.168.1.5:8765',
              errorText: _error,
              errorMaxLines: 4,
            ),
          ),
          const SizedBox(height: 16),
          FilledButton(onPressed: _testing ? null : _save, child: Text(_testing ? 'Testing...' : 'Test and save')),
        ]),
      );
}
