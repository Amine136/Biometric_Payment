import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/api_client.dart';
import '../models/models.dart';
import '../state/providers.dart';
import '../widgets/amount_keypad.dart';
import '../widgets/capture_camera.dart';
import '../widgets/result_dialog.dart';

/// The till. Step 1: the seller keys in an amount. Step 2: the seller scans the customer.
///
/// The scan and the charge are one backend call (`POST /payment/charge`). The app never receives
/// an identity and then asks to charge it -- that round trip would let a client claim a customer
/// it never scanned.
class PaymentScreen extends ConsumerStatefulWidget {
  const PaymentScreen({super.key, required this.modality});

  final Modality modality;

  @override
  ConsumerState<PaymentScreen> createState() => _PaymentScreenState();
}

class _PaymentScreenState extends ConsumerState<PaymentScreen> {
  int? _amountCents;
  bool _busy = false;

  static const _currency = 'eur';

  Future<void> _onCaptured(File image) async {
    final amount = _amountCents;
    if (amount == null) return;

    setState(() => _busy = true);
    try {
      final receipt = await ref.read(paymentServiceProvider).charge(
            modality: widget.modality,
            amountCents: amount,
            image: image,
            currency: _currency,
          );
      if (!mounted) return;
      await showDialog<void>(
        context: context,
        barrierDismissible: false,
        builder: (_) => ChargeSuccessDialog(receipt: receipt),
      );
      // A completed sale returns the till to a fresh amount rather than reusing the last one.
      if (mounted) setState(() => _amountCents = null);
      ref.invalidate(historyProvider);
    } on ApiException catch (error) {
      if (!mounted) return;
      await showDialog<void>(
        context: context,
        builder: (_) => ChargeFailureDialog(
          error: error,
          onRetry: () {}, // staying on the camera is the retry
        ),
      );
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final amount = _amountCents;

    if (amount == null) {
      return Scaffold(
        appBar: AppBar(title: Text('${widget.modality.label} payment')),
        body: SafeArea(
          child: AmountKeypad(
            currency: _currency,
            confirmLabel: 'Scan ${widget.modality.label.toLowerCase()}',
            onConfirm: (cents) => setState(() => _amountCents = cents),
          ),
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: Text(formatAmount(amount, _currency)),
        leading: IconButton(
          icon: const Icon(Icons.arrow_back),
          tooltip: 'Change amount',
          onPressed: _busy ? null : () => setState(() => _amountCents = null),
        ),
      ),
      body: Column(
        children: [
          Container(
            width: double.infinity,
            color: Theme.of(context).colorScheme.secondaryContainer,
            padding: const EdgeInsets.symmetric(vertical: 10, horizontal: 16),
            child: Text(
              'Scan the customer’s ${widget.modality == Modality.iris ? 'eye' : 'palm'} to '
              'charge ${formatAmount(amount, _currency)}',
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.bodyMedium,
            ),
          ),
          Expanded(
            child: CaptureCamera(
              modality: widget.modality,
              busy: _busy,
              actionLabel: 'Charge ${formatAmount(amount, _currency)}',
              onCaptured: _onCaptured,
            ),
          ),
        ],
      ),
    );
  }
}
