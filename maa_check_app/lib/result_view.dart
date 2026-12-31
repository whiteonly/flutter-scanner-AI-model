import 'package:flutter/material.dart';

import 'label_server.dart';

/// Title, colour and icon for each answer. The words matter: colour alone is
/// not readable for everyone.
(String, Color, IconData) lookOf(CheckResult r) {
  const green = Color(0xFF0A7A3A), orange = Color(0xFF9A5200), red = Color(0xFFB00020), grey = Color(0xFF445066);
  if (r.result == 'GENUINE' && r.notes.isNotEmpty) return ('CHECK CAREFULLY', orange, Icons.warning_amber);
  final (title, color, icon) = switch (r.result) {
    'GENUINE' => ('VALID LABEL', green, Icons.check_circle),
    'SUSPICIOUS' => ('SUSPICIOUS', orange, Icons.warning_amber),
    'FAKE' => ('FAKE', red, Icons.cancel),
    'RECALLED' => ('DO NOT USE', red, Icons.block),
    'OFFLINE' => ('NO CONNECTION', grey, Icons.wifi_off),
    _ => ('TAKE ANOTHER PICTURE', grey, Icons.photo_camera),
  };
  return (r.title ?? title, color, icon);
}

class ResultView extends StatelessWidget {
  const ResultView({super.key, required this.result, required this.onAgain, required this.onPhoto});

  final CheckResult result;
  final VoidCallback onAgain, onPhoto;

  @override
  Widget build(BuildContext context) {
    final (title, color, icon) = lookOf(result);
    final text = Theme.of(context).textTheme;
    final rows = {'Product': result.product, 'Batch': result.batch, 'Expiry': result.expiry};
    return ListView(
      padding: const EdgeInsets.all(20),
      children: [
        Container(
          padding: const EdgeInsets.all(20),
          decoration: BoxDecoration(border: Border.all(color: color, width: 2), borderRadius: BorderRadius.circular(12)),
          child: Column(children: [
            Icon(icon, color: color, size: 64),
            const SizedBox(height: 8),
            Text(title,
                textAlign: TextAlign.center,
                style: text.headlineMedium?.copyWith(color: color, fontWeight: FontWeight.bold)),
            const SizedBox(height: 8),
            Text(result.message, textAlign: TextAlign.center, style: text.bodyLarge),
            if (result.serial != null) ...[
              const SizedBox(height: 16),
              Text(result.serial!, style: text.titleLarge?.copyWith(fontWeight: FontWeight.bold)),
            ],
            for (final e in rows.entries)
              if (e.value != null)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text('${e.key}: ${e.value}', style: text.bodyLarge),
                ),
            for (final n in result.notes)
              Padding(
                padding: const EdgeInsets.only(top: 12),
                child: Text(n,
                    textAlign: TextAlign.center, style: text.bodyLarge?.copyWith(fontWeight: FontWeight.bold)),
              ),
          ]),
        ),
        const SizedBox(height: 20),
        if (result.worthAnotherTry) ...[
          FilledButton.icon(
              onPressed: onPhoto, icon: const Icon(Icons.photo_camera), label: const Text('Take a sharp picture')),
          const SizedBox(height: 8),
          OutlinedButton(onPressed: onAgain, child: const Text('Back to live scan')),
        ] else
          FilledButton.icon(
              onPressed: onAgain, icon: const Icon(Icons.qr_code_scanner), label: const Text('Scan another label')),
      ],
    );
  }
}
