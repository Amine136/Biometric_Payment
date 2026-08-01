import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_stripe/flutter_stripe.dart' as stripe;
import 'package:go_router/go_router.dart';

import '../core/api_client.dart';
import '../core/config.dart';
import '../state/providers.dart';

/// Card on file.
///
/// A till charge runs `off_session`: the customer is not present with their phone, they only
/// presented a palm or an eye. Stripe therefore requires a payment method saved in advance, which
/// is what this screen does via a SetupIntent.
///
/// With PAYMENT_PROVIDER=mock the backend fabricates a test card and this screen just confirms,
/// so the whole flow is demoable with no Stripe keys and no network.
class CardSetupScreen extends ConsumerStatefulWidget {
  const CardSetupScreen({super.key});

  @override
  ConsumerState<CardSetupScreen> createState() => _CardSetupScreenState();
}

class _CardSetupScreenState extends ConsumerState<CardSetupScreen> {
  bool _busy = false;
  String? _error;

  Future<void> _save() async {
    setState(() {
      _busy = true;
      _error = null;
    });

    try {
      final payments = ref.read(paymentServiceProvider);
      final intent = await payments.createSetupIntent();

      if (intent.isMock) {
        // Mock provider: nothing to collect, the backend attaches a test card.
        await payments.confirmCard();
      } else {
        if (!AppConfig.stripeEnabled) {
          throw ApiException(
            'The backend is in Stripe mode but the app has no publishable key. Pass '
            '--dart-define=STRIPE_PUBLISHABLE_KEY=pk_test_...',
          );
        }

        // PaymentSheet, not the inline CardField. CardField is an embedded Android platform
        // view, and on this Flutter/flutter_stripe pairing re-displaying it after the save
        // throws `IllegalStateException: ... already added to a parent view` inside
        // PlatformViewsController, which the engine turns into a SIGABRT -- the app vanished
        // every time a first card was saved. PaymentSheet runs in its own native activity, so
        // no platform view is embedded in this tree at all.
        await stripe.Stripe.instance.initPaymentSheet(
          paymentSheetParameters: stripe.SetupPaymentSheetParameters(
            setupIntentClientSecret: intent.clientSecret,
            customerId: intent.customerId,
            merchantDisplayName: 'Biometric Payment',
          ),
        );
        await stripe.Stripe.instance.presentPaymentSheet();

        // No payment method id to send: the sheet attaches the card to the customer on Stripe's
        // side, so the backend reads it back with sync_payment_method and stores brand/last4.
        await payments.confirmCard();
      }

      await ref.read(sessionProvider.notifier).refresh();
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Card saved. You can now pay by biometrics.')),
      );
      // Not an unconditional pop: this screen is reachable with nothing beneath it -- enroll
      // arrives via pushReplacement, and the session refresh above notifies the router's
      // refreshListenable, which re-resolves the stack. Popping the last route empties the
      // Navigator and Android finishes the activity, so a successful save closed the app.
      if (context.canPop()) {
        context.pop();
      } else {
        context.go('/');
      }
    } on ApiException catch (e) {
      setState(() => _error = e.message);
    } on stripe.StripeException catch (e) {
      // Dismissing the sheet is a choice, not a failure -- leave the screen as it was.
      if (e.error.code == stripe.FailureCode.Canceled) return;
      setState(() => _error = e.error.localizedMessage ?? 'Card setup failed');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final user = ref.watch(sessionProvider).value;

    return Scaffold(
      appBar: AppBar(title: const Text('Payment card')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (user?.hasPaymentMethod ?? false)
                Card(
                  child: ListTile(
                    leading: const Icon(Icons.credit_card),
                    title: Text(user!.cardLabel),
                    subtitle: const Text('Current card on file'),
                  ),
                ),
              const SizedBox(height: 16),
              Text(
                'Your card is charged when a shop identifies you by iris or palmprint. '
                'The card details go straight to the payment provider — this app’s server '
                'never stores a card number.',
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 24),
              if (AppConfig.stripeEnabled)
                Container(
                  padding: const EdgeInsets.all(16),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.surfaceContainerHighest,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Row(
                    children: [
                      const Icon(Icons.lock_outline),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          'Tap below to enter your card in Stripe’s secure sheet. Test mode: use '
                          '4242 4242 4242 4242, any future expiry, any CVC.',
                          style: theme.textTheme.bodySmall,
                        ),
                      ),
                    ],
                  ),
                )
              else
                Container(
                  padding: const EdgeInsets.all(16),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.surfaceContainerHighest,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Row(
                    children: [
                      const Icon(Icons.science_outlined),
                      const SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          'Demo mode: a test card is attached automatically. To use Stripe test '
                          'mode instead, set STRIPE_PUBLISHABLE_KEY in the app and '
                          'PAYMENT_PROVIDER=stripe on the server.',
                          style: theme.textTheme.bodySmall,
                        ),
                      ),
                    ],
                  ),
                ),
              if (_error != null) ...[
                const SizedBox(height: 16),
                Text(_error!, style: TextStyle(color: theme.colorScheme.error)),
              ],
              const SizedBox(height: 24),
              FilledButton(
                onPressed: _busy ? null : _save,
                style: FilledButton.styleFrom(
                  padding: const EdgeInsets.symmetric(vertical: 16),
                ),
                child: _busy
                    ? const SizedBox(
                        height: 20,
                        width: 20,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    : const Text('Save card'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
