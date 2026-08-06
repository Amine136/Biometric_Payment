import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_stripe/flutter_stripe.dart' as stripe;
import 'package:go_router/go_router.dart';

import 'core/config.dart';
import 'core/server_address.dart';
import 'screens/agent_chat_screen.dart';
import 'screens/auth_screens.dart';
import 'screens/card_setup_screen.dart';
import 'screens/enroll_screen.dart';
import 'screens/history_screen.dart';
import 'screens/home_screen.dart';
import 'screens/payment_screen.dart';
import 'state/providers.dart';


Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  if (AppConfig.stripeEnabled) {
    stripe.Stripe.publishableKey = AppConfig.stripePublishableKey;
    await stripe.Stripe.instance.applySettings();
  }

  // Read before the first frame so the app never briefly points at the compiled-in default and
  // fires a doomed request against it.
  final serverAddress = await ServerAddress.load();

  runApp(
    ProviderScope(
      overrides: [serverAddressProvider.overrideWith((ref) => serverAddress)],
      child: const BiometricPaymentApp(),
    ),
  );
}

class BiometricPaymentApp extends ConsumerWidget {
  const BiometricPaymentApp({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final router = ref.watch(routerProvider);
    final scheme = ColorScheme.fromSeed(seedColor: const Color(0xFF1D4E89));

    return MaterialApp.router(
      title: 'Biometric Payment',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: scheme,
        useMaterial3: true,
        inputDecorationTheme: const InputDecorationTheme(border: OutlineInputBorder()),
      ),
      routerConfig: router,
    );
  }
}

/// Router with an auth gate: everything except /login and /register requires a session.
final routerProvider = Provider<GoRouter>((ref) {
  final refresh = ValueNotifier<int>(0);
  ref.listen(sessionProvider, (_, __) => refresh.value++);
  ref.onDispose(refresh.dispose);

  return GoRouter(
    initialLocation: '/',
    refreshListenable: refresh,
    redirect: (context, state) {
      final session = ref.read(sessionProvider);

      // Hold the current route while the stored token is being validated.
      if (session.isLoading) return null;

      final signedIn = session.valueOrNull != null;
      final atAuthScreen = state.matchedLocation == '/login' ||
          state.matchedLocation == '/register';

      if (!signedIn && !atAuthScreen) return '/login';
      if (signedIn && atAuthScreen) return '/';
      return null;
    },
    routes: [
      GoRoute(path: '/', builder: (_, __) => const HomeScreen()),
      GoRoute(path: '/login', builder: (_, __) => const LoginScreen()),
      GoRoute(path: '/register', builder: (_, __) => const RegisterScreen()),
      GoRoute(path: '/card', builder: (_, __) => const CardSetupScreen()),
      GoRoute(path: '/history', builder: (_, __) => const HistoryScreen()),
      GoRoute(path: '/chat', builder: (_, __) => const AgentChatScreen()),

      GoRoute(
        path: '/enroll/:modality',
        builder: (_, state) =>
            EnrollScreen(modality: modalityFromPath(state.pathParameters['modality'])),
      ),
      GoRoute(
        path: '/pay/:modality',
        builder: (_, state) =>
            PaymentScreen(modality: modalityFromPath(state.pathParameters['modality'])),
      ),
    ],
  );
});
