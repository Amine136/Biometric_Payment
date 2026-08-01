import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../models/models.dart';
import '../state/providers.dart';

/// The hub: the four interfaces of the architecture report, plus the readiness banner.
///
/// There are no roles. The same account enrols its own biometrics and can also act as the till
/// and take a payment from someone else.
class HomeScreen extends ConsumerWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final session = ref.watch(sessionProvider);
    final theme = Theme.of(context);

    return Scaffold(
      appBar: AppBar(
        title: const Text('Biometric Payment'),
        actions: [
          IconButton(
            tooltip: 'History',
            icon: const Icon(Icons.receipt_long_outlined),
            onPressed: () => context.push('/history'),
          ),
          IconButton(
            tooltip: 'Sign out',
            icon: const Icon(Icons.logout),
            onPressed: () => ref.read(sessionProvider.notifier).logout(),
          ),
        ],
      ),
      body: session.when(
        loading: () => const Center(child: CircularProgressIndicator()),
        error: (e, _) => Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text('$e', textAlign: TextAlign.center),
                const SizedBox(height: 16),
                OutlinedButton(
                  onPressed: () => ref.read(sessionProvider.notifier).refresh(),
                  child: const Text('Retry'),
                ),
              ],
            ),
          ),
        ),
        data: (user) {
          if (user == null) return const SizedBox.shrink();
          return RefreshIndicator(
            onRefresh: () => ref.read(sessionProvider.notifier).refresh(),
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                Card(
                  child: ListTile(
                    leading: CircleAvatar(child: Text(user.fullName.characters.first)),
                    title: Text(user.fullName),
                    subtitle: Text(user.cardLabel),
                    trailing: TextButton(
                      onPressed: () => context.push('/card'),
                      child: Text(user.hasPaymentMethod ? 'Change' : 'Add card'),
                    ),
                  ),
                ),
                if (!user.hasPaymentMethod)
                  _Banner(
                    icon: Icons.credit_card_off_outlined,
                    color: theme.colorScheme.errorContainer,
                    text: 'You have no card on file. You can be identified at a till, but a '
                        'payment will be refused until you add one.',
                  ),
                if (!user.enrolledIris && !user.enrolledPalm)
                  _Banner(
                    icon: Icons.info_outline,
                    color: theme.colorScheme.secondaryContainer,
                    text: 'Enrol an iris or a palmprint so tills can recognise you.',
                  ),
                const SizedBox(height: 8),
                Text('Enrolment', style: theme.textTheme.titleSmall),
                const SizedBox(height: 8),
                _ActionCard(
                  icon: Icons.remove_red_eye_outlined,
                  title: 'Register my iris',
                  subtitle: user.enrolledIris ? 'Enrolled — tap to replace' : 'Not enrolled',
                  done: user.enrolledIris,
                  onTap: () => context.push('/enroll/iris'),
                ),
                _ActionCard(
                  icon: Icons.back_hand_outlined,
                  title: 'Register my palmprint',
                  subtitle: user.enrolledPalm ? 'Enrolled — tap to replace' : 'Not enrolled',
                  done: user.enrolledPalm,
                  onTap: () => context.push('/enroll/palm'),
                ),
                const SizedBox(height: 20),
                Text('Take a payment', style: theme.textTheme.titleSmall),
                Padding(
                  padding: const EdgeInsets.only(top: 4, bottom: 8),
                  child: Text(
                    'Enter an amount, then scan the customer. They are identified by their '
                    'biometrics, not by this account.',
                    style: theme.textTheme.bodySmall,
                  ),
                ),
                _ActionCard(
                  icon: Icons.point_of_sale_outlined,
                  title: 'Iris payment',
                  subtitle: 'Scan a customer’s eye',
                  onTap: () => context.push('/pay/iris'),
                ),
                _ActionCard(
                  icon: Icons.pan_tool_outlined,
                  title: 'Palm payment',
                  subtitle: 'Scan a customer’s palm',
                  onTap: () => context.push('/pay/palm'),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}

class _ActionCard extends StatelessWidget {
  const _ActionCard({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.onTap,
    this.done = false,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final VoidCallback onTap;
  final bool done;

  @override
  Widget build(BuildContext context) => Card(
        margin: const EdgeInsets.symmetric(vertical: 4),
        child: ListTile(
          leading: Icon(icon, size: 32),
          title: Text(title),
          subtitle: Text(subtitle),
          trailing: done
              ? Icon(Icons.check_circle, color: Theme.of(context).colorScheme.primary)
              : const Icon(Icons.chevron_right),
          onTap: onTap,
        ),
      );
}

class _Banner extends StatelessWidget {
  const _Banner({required this.icon, required this.text, required this.color});

  final IconData icon;
  final String text;
  final Color color;

  @override
  Widget build(BuildContext context) => Container(
        margin: const EdgeInsets.only(top: 12),
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(color: color, borderRadius: BorderRadius.circular(12)),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(icon, size: 20),
            const SizedBox(width: 12),
            Expanded(child: Text(text, style: Theme.of(context).textTheme.bodySmall)),
          ],
        ),
      );
}

/// Kept next to the home screen: both payment routes need the same modality lookup.
Modality modalityFromPath(String? value) =>
    value == 'palm' ? Modality.palm : Modality.iris;
