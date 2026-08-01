/// Build-time configuration.
///
/// Override at run time without editing this file:
///   flutter run --dart-define=API_BASE_URL=http://192.168.1.20:8000/api/v1
///
/// Note for Android emulators: `localhost` is the emulator itself, the host machine is
/// 10.0.2.2. On a physical phone use the machine's LAN address and start uvicorn with
/// `--host 0.0.0.0`.
class AppConfig {
  static const String apiBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: 'http://10.0.2.2:8000/api/v1',
  );

  /// Publishable key (pk_test_...). The secret key lives only on the backend.
  static const String stripePublishableKey = String.fromEnvironment(
    'STRIPE_PUBLISHABLE_KEY',
    defaultValue: '',
  );

  static bool get stripeEnabled => stripePublishableKey.isNotEmpty;
}
