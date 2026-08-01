import 'package:flutter/material.dart';

import '../core/api_client.dart';
import '../models/models.dart';

/// Success sheet: who was identified, how confidently, and what they were charged.
class ChargeSuccessDialog extends StatelessWidget {
  const ChargeSuccessDialog({super.key, required this.receipt});

  final ChargeReceipt receipt;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return AlertDialog(
      icon: Icon(Icons.check_circle, color: theme.colorScheme.primary, size: 48),
      title: const Text('Payment accepted'),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            formatAmount(receipt.amountCents, receipt.currency),
            style: theme.textTheme.headlineMedium?.copyWith(fontWeight: FontWeight.w600),
          ),
          const SizedBox(height: 16),
          _Row(label: 'Customer', value: receipt.payerName),
          _Row(
            label: 'Card',
            value: receipt.cardLast4 == null
                ? '-'
                : '${receipt.cardBrand ?? 'card'} •••• ${receipt.cardLast4}',
          ),
          _Row(label: 'Identified by', value: receipt.modality),
          _Row(label: 'Match', value: '${(receipt.similarity * 100).toStringAsFixed(1)}%'),
          _Row(label: 'Transaction', value: '#${receipt.transactionId}'),
        ],
      ),
      actions: [
        FilledButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('Done'),
        ),
      ],
    );
  }
}

/// Failure sheet.
///
/// The reason codes mean genuinely different things to a seller, so they are never collapsed into
/// one "payment failed": a rescan fixes a NO_MATCH, but nothing the seller does fixes a customer
/// who never enrolled a card.
///
/// CAPTURE_REJECTED is a fifth, different kind again: the scan never got as far as a comparison,
/// so nobody was identified and no payment was attempted. It is the only one where the fix is the
/// *seller's* framing rather than anything about the customer, which is why it carries the
/// gate-specific guidance instead of "customer not recognised".
class ChargeFailureDialog extends StatelessWidget {
  const ChargeFailureDialog({super.key, required this.error, this.onRetry});

  final ApiException error;
  final VoidCallback? onRetry;

  ({IconData icon, String title, String advice, bool retryable}) get _presentation {
    switch (error.code) {
      case 'CAPTURE_REJECTED':
        // Nothing was identified and nothing was charged: the image failed a quality gate before
        // any comparison happened. The reason maps to one concrete fix.
        final reject = CaptureReject.fromWire(error.details?['reason'] as String?);
        return (
          icon: Icons.center_focus_weak_outlined,
          title: reject.title,
          advice: reject.guidance,
          retryable: true,
        );
      case 'NO_MATCH':
        return (
          icon: Icons.person_search_outlined,
          title: 'Customer not recognised',
          advice: 'No enrolled customer matches this scan. Ask them to try again, or to enrol '
              'if this is their first visit.',
          retryable: true,
        );
      case 'AMBIGUOUS':
        return (
          icon: Icons.people_outline,
          title: 'Match not certain',
          advice: 'Several enrolled people match this scan closely, so the payment was refused. '
              'Rescan carefully, or use the other biometric.',
          retryable: true,
        );
      case 'NO_PAYMENT_METHOD':
        return (
          icon: Icons.credit_card_off_outlined,
          title: 'No card on file',
          advice: 'The customer was identified, but has not registered a card. They need to add '
              'one from their own account before paying.',
          retryable: false,
        );
      case 'CHARGE_DECLINED':
        return (
          icon: Icons.money_off_csred_outlined,
          title: 'Card declined',
          advice: error.message,
          retryable: false,
        );
      case 'NETWORK':
        return (
          icon: Icons.wifi_off_outlined,
          title: 'Server unreachable',
          advice: error.message,
          retryable: true,
        );
      default:
        return (
          icon: Icons.error_outline,
          title: 'Payment failed',
          advice: error.message,
          retryable: true,
        );
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final p = _presentation;
    final similarity = error.details?['similarity'];

    return AlertDialog(
      icon: Icon(p.icon, color: theme.colorScheme.error, size: 48),
      title: Text(p.title),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(p.advice),
          if (similarity is num) ...[
            const SizedBox(height: 12),
            Text(
              'Best match: ${(similarity * 100).toStringAsFixed(1)}%',
              style: theme.textTheme.bodySmall,
            ),
          ],
        ],
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('Close'),
        ),
        if (p.retryable && onRetry != null)
          FilledButton(
            onPressed: () {
              Navigator.of(context).pop();
              onRetry!();
            },
            child: const Text('Rescan'),
          ),
      ],
    );
  }
}

class _Row extends StatelessWidget {
  const _Row({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.symmetric(vertical: 3),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text(label, style: Theme.of(context).textTheme.bodySmall),
            Flexible(child: Text(value, textAlign: TextAlign.end)),
          ],
        ),
      );
}
