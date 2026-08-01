import 'package:dio/dio.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/config.dart';
import '../core/server_address.dart';
import '../state/providers.dart';

/// Lets the user point the app at a different backend without rebuilding it.
///
/// The dev backend runs on a laptop whose LAN address changes with the network, so this is the
/// difference between "type four numbers" and "rebuild and re-sideload a 172 MB APK".
class ServerAddressDialog extends ConsumerStatefulWidget {
  const ServerAddressDialog({super.key});

  static Future<void> show(BuildContext context) => showDialog<void>(
        context: context,
        builder: (_) => const ServerAddressDialog(),
      );

  @override
  ConsumerState<ServerAddressDialog> createState() => _ServerAddressDialogState();
}

class _ServerAddressDialogState extends ConsumerState<ServerAddressDialog> {
  late final TextEditingController _field;
  bool _testing = false;
  String? _result;
  bool _ok = false;

  @override
  void initState() {
    super.initState();
    // Show host:port rather than the full URL -- the scheme and /api/v1 are noise the user
    // should not have to retype, and normalise() puts them back.
    _field = TextEditingController(
      text: ServerAddress.describe(ref.read(serverAddressProvider)),
    );
  }

  @override
  void dispose() {
    _field.dispose();
    super.dispose();
  }

  /// Hits /health on the typed address so a wrong value is caught here rather than as a
  /// confusing failure three screens later.
  Future<void> _test() async {
    final normalised = ServerAddress.normalise(_field.text);
    if (normalised == null) {
      setState(() {
        _ok = false;
        _result = 'That does not look like an address.';
      });
      return;
    }

    setState(() {
      _testing = true;
      _result = null;
    });

    try {
      final response = await Dio().get<dynamic>(
        ServerAddress.healthUrl(normalised),
        options: Options(
          receiveTimeout: const Duration(seconds: 6),
          sendTimeout: const Duration(seconds: 6),
        ),
      );
      final data = response.data;
      final backend = data is Map ? data['recognizer_backend'] : null;
      setState(() {
        _ok = true;
        _result = backend == null ? 'Connected.' : 'Connected — recogniser: $backend';
      });
    } on DioException {
      setState(() {
        _ok = false;
        _result = 'No answer. Check the backend is running and both devices share a network.';
      });
    } finally {
      if (mounted) setState(() => _testing = false);
    }
  }

  Future<void> _save() async {
    final normalised = ServerAddress.normalise(_field.text);
    if (normalised == null) {
      setState(() {
        _ok = false;
        _result = 'That does not look like an address.';
      });
      return;
    }
    await ServerAddress.save(normalised);
    ref.read(serverAddressProvider.notifier).state = normalised;
    if (mounted) Navigator.of(context).pop();
  }

  Future<void> _reset() async {
    await ServerAddress.clear();
    ref.read(serverAddressProvider.notifier).state = AppConfig.apiBaseUrl;
    if (mounted) Navigator.of(context).pop();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return AlertDialog(
      title: const Text('Backend address'),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            'The address of the machine running the backend. On a laptop, run '
            '`hostname -I` to find it.',
            style: theme.textTheme.bodySmall,
          ),
          const SizedBox(height: 16),
          TextField(
            controller: _field,
            autocorrect: false,
            keyboardType: TextInputType.url,
            decoration: const InputDecoration(
              labelText: 'Address',
              hintText: '10.212.94.135',
              prefixIcon: Icon(Icons.dns_outlined),
              helperText: 'Port 8000 is assumed',
            ),
            onSubmitted: (_) => _test(),
          ),
          if (_result != null) ...[
            const SizedBox(height: 12),
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(
                  _ok ? Icons.check_circle : Icons.error_outline,
                  size: 18,
                  color: _ok ? theme.colorScheme.primary : theme.colorScheme.error,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    _result!,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: _ok ? theme.colorScheme.primary : theme.colorScheme.error,
                    ),
                  ),
                ),
              ],
            ),
          ],
        ],
      ),
      actions: [
        TextButton(onPressed: _testing ? null : _reset, child: const Text('Reset')),
        TextButton(
          onPressed: _testing ? null : _test,
          child: _testing
              ? const SizedBox(height: 16, width: 16, child: CircularProgressIndicator(strokeWidth: 2))
              : const Text('Test'),
        ),
        FilledButton(onPressed: _testing ? null : _save, child: const Text('Save')),
      ],
    );
  }
}
