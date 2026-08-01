import 'package:flutter_secure_storage/flutter_secure_storage.dart';

import 'config.dart';

/// Where the backend lives, editable on the phone instead of baked in at build time.
///
/// The compiled-in [AppConfig.apiBaseUrl] is only a default. A laptop running the dev backend
/// gets a new LAN address every time it joins a different network, and rebuilding a 172 MB APK
/// to change four numbers is absurd -- so the address is stored on the device and can be typed
/// into the login screen.
class ServerAddress {
  const ServerAddress._();

  static const _key = 'api_base_url';
  static const _storage = FlutterSecureStorage();

  /// Port and path are fixed by the backend, so the user only has to know the host.
  static const _defaultPort = 8000;
  static const _apiPath = '/api/v1';

  /// The stored address, or the compiled-in default when nothing has been saved.
  static Future<String> load() async {
    final saved = await _storage.read(key: _key);
    return (saved == null || saved.isEmpty) ? AppConfig.apiBaseUrl : saved;
  }

  static Future<void> save(String baseUrl) => _storage.write(key: _key, value: baseUrl);

  /// Forget the override and fall back to the compiled-in default.
  static Future<void> clear() => _storage.delete(key: _key);

  /// Turns whatever the user typed into a full base URL.
  ///
  /// All of these become `http://10.0.0.5:8000/api/v1`:
  ///   `10.0.0.5`  `10.0.0.5:8000`  `http://10.0.0.5:8000`  `http://10.0.0.5:8000/api/v1`
  ///
  /// Returns null if it cannot be parsed into something with a host, so the caller can show a
  /// validation message rather than saving a URL that will fail on every request.
  static String? normalise(String raw) {
    var text = raw.trim();
    if (text.isEmpty) return null;

    // A bare host or host:port has no scheme; Uri would read "10.0.0.5:8000" as scheme "10.0.0.5".
    if (!text.contains('://')) text = 'http://$text';

    final Uri parsed;
    try {
      parsed = Uri.parse(text);
    } on FormatException {
      return null;
    }
    if (parsed.host.isEmpty) return null;

    var path = parsed.path.replaceAll(RegExp(r'/+$'), '');
    if (path.isEmpty) path = _apiPath;

    return Uri(
      scheme: parsed.scheme.isEmpty ? 'http' : parsed.scheme,
      host: parsed.host,
      port: parsed.hasPort ? parsed.port : _defaultPort,
      path: path,
    ).toString();
  }

  /// `/health` sits outside the versioned API, so it is derived from the origin, not the base URL.
  static String healthUrl(String baseUrl) =>
      Uri.parse(baseUrl).replace(path: '/health', query: null).toString();

  /// Just the `host:port`, for showing the current target compactly in the UI.
  static String describe(String baseUrl) {
    final uri = Uri.parse(baseUrl);
    return uri.hasPort ? '${uri.host}:${uri.port}' : uri.host;
  }
}
