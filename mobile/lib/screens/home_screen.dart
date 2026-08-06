import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../models/models.dart';
import '../state/providers.dart';

class HomeScreen extends ConsumerWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final session = ref.watch(sessionProvider);
    final theme = Theme.of(context);

    return Scaffold(
      backgroundColor: const Color(0xFF0F172A),
      appBar: AppBar(
        backgroundColor: const Color(0xFF0F172A),
        elevation: 0,
        title: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(6),
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(10),
                gradient: const LinearGradient(colors: [Color(0xFF3B82F6), Color(0xFF8B5CF6)]),
              ),
              child: const Icon(Icons.fingerprint, color: Colors.white, size: 22),
            ),
            const SizedBox(width: 10),
            const Text(
              'Biometric Pay',
              style: TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 19),
            ),
          ],
        ),
        actions: [
          IconButton(
            tooltip: 'AI Agent Chat',
            icon: const Icon(Icons.psychology_outlined, color: Color(0xFF60A5FA)),
            onPressed: () => context.push('/chat'),
          ),
          IconButton(
            tooltip: 'History',
            icon: const Icon(Icons.receipt_long_outlined, color: Color(0xFF94A3B8)),
            onPressed: () => context.push('/history'),
          ),
          IconButton(
            tooltip: 'Sign out',
            icon: const Icon(Icons.logout, color: Color(0xFFF87171)),
            onPressed: () => ref.read(sessionProvider.notifier).logout(),
          ),
        ],
      ),
      body: session.when(
        loading: () => const Center(child: CircularProgressIndicator(color: Color(0xFF3B82F6))),
        error: (e, _) => Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text('$e', textAlign: TextAlign.center, style: const TextStyle(color: Colors.white70)),
                const SizedBox(height: 16),
                OutlinedButton(
                  onPressed: () => ref.read(sessionProvider.notifier).refresh(),
                  style: OutlinedButton.styleFrom(foregroundColor: const Color(0xFF60A5FA)),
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
                // User Profile & Payment Method Hero Card
                Container(
                  padding: const EdgeInsets.all(20),
                  decoration: BoxDecoration(
                    borderRadius: BorderRadius.circular(24),
                    gradient: const LinearGradient(
                      begin: Alignment.topLeft,
                      end: Alignment.bottomRight,
                      colors: [Color(0xFF1E293B), Color(0xFF0F172A)],
                    ),
                    border: Border.all(color: Colors.white.withOpacity(0.12)),
                    boxShadow: [
                      BoxShadow(
                        color: Colors.black.withOpacity(0.3),
                        blurRadius: 16,
                        offset: const Offset(0, 6),
                      ),
                    ],
                  ),
                  child: Column(
                    children: [
                      Row(
                        children: [
                          CircleAvatar(
                            radius: 26,
                            backgroundColor: const Color(0xFF3B82F6),
                            child: Text(
                              user.fullName.characters.first,
                              style: const TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 20),
                            ),
                          ),
                          const SizedBox(width: 14),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  user.fullName,
                                  style: const TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.bold),
                                ),
                                const SizedBox(height: 4),
                                Row(
                                  children: [
                                    Icon(
                                      user.hasPaymentMethod ? Icons.credit_card : Icons.credit_card_off,
                                      size: 16,
                                      color: user.hasPaymentMethod ? const Color(0xFF34D399) : const Color(0xFFF87171),
                                    ),
                                    const SizedBox(width: 6),
                                    Text(
                                      user.cardLabel,
                                      style: TextStyle(
                                        color: user.hasPaymentMethod ? const Color(0xFF34D399) : const Color(0xFFF87171),
                                        fontSize: 13,
                                      ),
                                    ),
                                  ],
                                ),
                              ],
                            ),
                          ),
                          TextButton(
                            onPressed: () => context.push('/card'),
                            style: TextButton.styleFrom(
                              foregroundColor: const Color(0xFF60A5FA),
                              backgroundColor: const Color(0xFF3B82F6).withOpacity(0.15),
                              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                            ),
                            child: Text(user.hasPaymentMethod ? 'Manage' : 'Add card'),
                          ),
                        ],
                      ),
                      const SizedBox(height: 16),
                      const Divider(color: Colors.white12, height: 1),
                      const SizedBox(height: 14),
                      Row(
                        children: [
                          _StatusBadge(
                            label: 'Iris Scanner',
                            isDone: user.enrolledIris,
                            icon: Icons.remove_red_eye,
                          ),
                          const SizedBox(width: 10),
                          _StatusBadge(
                            label: 'Palmprint Scanner',
                            isDone: user.enrolledPalm,
                            icon: Icons.back_hand,
                          ),
                        ],
                      ),
                    ],
                  ),
                ),

                const SizedBox(height: 20),

                // AI Assistant Featured Banner
                GestureDetector(
                  onTap: () => context.push('/chat'),
                  child: Container(
                    padding: const EdgeInsets.all(18),
                    decoration: BoxDecoration(
                      borderRadius: BorderRadius.circular(20),
                      gradient: const LinearGradient(
                        colors: [Color(0xFF2563EB), Color(0xFF7C3AED)],
                        begin: Alignment.topLeft,
                        end: Alignment.bottomRight,
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: const Color(0xFF2563EB).withOpacity(0.35),
                          blurRadius: 16,
                          offset: const Offset(0, 6),
                        ),
                      ],
                    ),
                    child: Row(
                      children: [
                        Container(
                          padding: const EdgeInsets.all(12),
                          decoration: BoxDecoration(
                            color: Colors.white.withOpacity(0.2),
                            shape: BoxShape.circle,
                          ),
                          child: const Icon(Icons.psychology, color: Colors.white, size: 28),
                        ),
                        const SizedBox(width: 14),
                        const Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                children: [
                                  Text(
                                    'AI Payment Assistant',
                                    style: TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 16),
                                  ),
                                  SizedBox(width: 6),
                                  Icon(Icons.auto_awesome, color: Colors.amber, size: 16),
                                ],
                              ),
                              SizedBox(height: 4),
                              Text(
                                'Fraud security pre-check, merchant risk & payment RAG',
                                style: TextStyle(color: Colors.white70, fontSize: 12),
                              ),
                            ],
                          ),
                        ),
                        const Icon(Icons.chevron_right, color: Colors.white),
                      ],
                    ),
                  ),
                ),

                const SizedBox(height: 24),
                const Text(
                  'Biometric Enrolment',
                  style: TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 16),
                ),
                const SizedBox(height: 10),

                _ProActionCard(
                  icon: Icons.remove_red_eye_outlined,
                  title: 'Register Iris Biometrics',
                  subtitle: user.enrolledIris ? 'Iris Enrolled — Tap to re-scan' : 'Not enrolled — Required for eye checkout',
                  isDone: user.enrolledIris,
                  accentColor: const Color(0xFF3B82F6),
                  onTap: () => context.push('/enroll/iris'),
                ),
                _ProActionCard(
                  icon: Icons.back_hand_outlined,
                  title: 'Register Palmprint Biometrics',
                  subtitle: user.enrolledPalm ? 'Palm Enrolled — Tap to re-scan' : 'Not enrolled — Required for hand checkout',
                  isDone: user.enrolledPalm,
                  accentColor: const Color(0xFF8B5CF6),
                  onTap: () => context.push('/enroll/palm'),
                ),

                const SizedBox(height: 24),
                const Text(
                  'Point of Sale Terminal',
                  style: TextStyle(color: Colors.white, fontWeight: FontWeight.bold, fontSize: 16),
                ),
                const SizedBox(height: 4),
                const Text(
                  'Enter payment amount, then scan customer iris or palm.',
                  style: TextStyle(color: Color(0xFF94A3B8), fontSize: 12),
                ),
                const SizedBox(height: 10),

                _ProActionCard(
                  icon: Icons.point_of_sale_outlined,
                  title: 'Take Iris Payment',
                  subtitle: 'Identify customer eye & charge card',
                  isDone: false,
                  accentColor: const Color(0xFF10B981),
                  onTap: () => context.push('/pay/iris'),
                ),
                _ProActionCard(
                  icon: Icons.pan_tool_outlined,
                  title: 'Take Palmprint Payment',
                  subtitle: 'Identify customer hand & charge card',
                  isDone: false,
                  accentColor: const Color(0xFFF59E0B),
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

class _StatusBadge extends StatelessWidget {
  const _StatusBadge({required this.label, required this.isDone, required this.icon});

  final String label;
  final bool isDone;
  final IconData icon;

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
        decoration: BoxDecoration(
          color: isDone ? const Color(0xFF10B981).withOpacity(0.15) : Colors.white.withOpacity(0.05),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(
            color: isDone ? const Color(0xFF10B981).withOpacity(0.3) : Colors.white12,
          ),
        ),
        child: Row(
          children: [
            Icon(icon, size: 16, color: isDone ? const Color(0xFF34D399) : const Color(0xFF94A3B8)),
            const SizedBox(width: 6),
            Expanded(
              child: Text(
                label,
                style: TextStyle(
                  color: isDone ? const Color(0xFF34D399) : const Color(0xFF94A3B8),
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
            Icon(
              isDone ? Icons.check_circle : Icons.radio_button_unchecked,
              size: 14,
              color: isDone ? const Color(0xFF34D399) : const Color(0xFF64748B),
            ),
          ],
        ),
      ),
    );
  }
}

class _ProActionCard extends StatelessWidget {
  const _ProActionCard({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.onTap,
    required this.accentColor,
    this.isDone = false,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final VoidCallback onTap;
  final Color accentColor;
  final bool isDone;

  @override
  Widget build(BuildContext context) {
    return Container(
      margin: const EdgeInsets.symmetric(vertical: 5),
      decoration: BoxDecoration(
        color: const Color(0xFF1E293B),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.white.withOpacity(0.08)),
      ),
      child: ListTile(
        contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
        leading: Container(
          padding: const EdgeInsets.all(10),
          decoration: BoxDecoration(
            color: accentColor.withOpacity(0.15),
            borderRadius: BorderRadius.circular(12),
          ),
          child: Icon(icon, color: accentColor, size: 24),
        ),
        title: Text(
          title,
          style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w600, fontSize: 15),
        ),
        subtitle: Text(
          subtitle,
          style: const TextStyle(color: Color(0xFF94A3B8), fontSize: 12),
        ),
        trailing: isDone
            ? const Icon(Icons.check_circle, color: Color(0xFF34D399))
            : const Icon(Icons.chevron_right, color: Color(0xFF64748B)),
        onTap: onTap,
      ),
    );
  }
}

/// Kept next to the home screen: both payment routes need the same modality lookup.
Modality modalityFromPath(String? value) =>
    value == 'palm' ? Modality.palm : Modality.iris;

