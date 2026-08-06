import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/api_client.dart';
import '../core/config.dart';
import '../models/models.dart';
import '../services/api_services.dart';

/// The backend base URL currently in force.
///
/// Overridden in `main()` with the address saved on the device, so the app comes up pointing where
/// it did last time. Writing to it rebuilds [apiClientProvider] and therefore every service.
final serverAddressProvider = StateProvider<String>((ref) => AppConfig.apiBaseUrl);

final apiClientProvider = Provider<ApiClient>((ref) {
  return ApiClient(baseUrl: ref.watch(serverAddressProvider));
});

final authServiceProvider =
    Provider<AuthService>((ref) => AuthService(ref.watch(apiClientProvider)));
final biometricServiceProvider =
    Provider<BiometricService>((ref) => BiometricService(ref.watch(apiClientProvider)));
final paymentServiceProvider =
    Provider<PaymentService>((ref) => PaymentService(ref.watch(apiClientProvider)));
final agentServiceProvider =
    Provider<AgentService>((ref) => AgentService(ref.watch(apiClientProvider)));


/// The signed-in user, or null. Everything that needs a fresh view of enrolment / card state
/// calls [SessionController.refresh].
class SessionController extends StateNotifier<AsyncValue<AppUser?>> {
  SessionController(this._auth) : super(const AsyncValue.loading()) {
    restore();
  }

  final AuthService _auth;

  Future<void> restore() async {
    state = const AsyncValue.loading();
    if (!await _auth.hasSession()) {
      state = const AsyncValue.data(null);
      return;
    }
    try {
      state = AsyncValue.data(await _auth.me());
    } on ApiException catch (error) {
      // A stale or invalid token must not wedge the app on a spinner.
      if (error.isUnauthorized) {
        await _auth.logout();
        state = const AsyncValue.data(null);
      } else {
        state = AsyncValue.error(error, StackTrace.current);
      }
    }
  }

  /// Re-reads /auth/me. Call after enrolling or attaching a card.
  Future<void> refresh() async {
    try {
      state = AsyncValue.data(await _auth.me());
    } on ApiException catch (error, stack) {
      state = AsyncValue.error(error, stack);
    }
  }

  Future<void> login(String email, String password) async {
    await _auth.login(email: email, password: password);
    await refresh();
  }

  Future<void> register({
    required String fullName,
    required String email,
    required String password,
    String? phone,
  }) async {
    await _auth.register(
      fullName: fullName,
      email: email,
      password: password,
      phone: phone,
    );
    await refresh();
  }

  Future<void> logout() async {
    await _auth.logout();
    state = const AsyncValue.data(null);
  }
}

final sessionProvider =
    StateNotifierProvider<SessionController, AsyncValue<AppUser?>>(
  (ref) => SessionController(ref.watch(authServiceProvider)),
);

/// Transaction history for the given role ("all" | "payer" | "seller").
///
/// The family key is the role alone, so it must also depend on the session: without that, the
/// cached list outlives a logout and the next account is served the previous account's history.
/// `autoDispose` drops it when the history screen closes, and watching [sessionProvider] refetches
/// when the signed-in user changes.
final historyProvider =
    FutureProvider.autoDispose.family<List<TransactionSummary>, String>((ref, role) async {
  ref.watch(sessionProvider);
  return ref.watch(paymentServiceProvider).history(role: role);
});
