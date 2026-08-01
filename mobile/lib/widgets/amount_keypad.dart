import 'package:flutter/material.dart';

import '../models/models.dart';

/// Till keypad: digits accumulate from the right, so tapping 2-5-0-0 gives 25.00.
class AmountKeypad extends StatefulWidget {
  const AmountKeypad({
    super.key,
    required this.onConfirm,
    this.currency = 'eur',
    this.confirmLabel = 'Scan to pay',
  });

  final void Function(int amountCents) onConfirm;
  final String currency;
  final String confirmLabel;

  @override
  State<AmountKeypad> createState() => _AmountKeypadState();
}

class _AmountKeypadState extends State<AmountKeypad> {
  int _cents = 0;

  static const _maxCents = 1000000; // mirrors MAX_AMOUNT_CENTS in routes/payment.py

  void _tapDigit(int digit) {
    final next = _cents * 10 + digit;
    if (next > _maxCents) return;
    setState(() => _cents = next);
  }

  void _backspace() => setState(() => _cents = _cents ~/ 10);

  void _clear() => setState(() => _cents = 0);

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Column(
      children: [
        Expanded(
          flex: 2,
          child: Center(
            child: Text(
              formatAmount(_cents, widget.currency),
              style: theme.textTheme.displayMedium?.copyWith(
                fontWeight: FontWeight.w600,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
          ),
        ),
        Expanded(
          flex: 5,
          child: GridView.count(
            crossAxisCount: 3,
            padding: const EdgeInsets.symmetric(horizontal: 24),
            childAspectRatio: 1.6,
            physics: const NeverScrollableScrollPhysics(),
            children: [
              for (var i = 1; i <= 9; i++) _Key(label: '$i', onTap: () => _tapDigit(i)),
              _Key(label: 'C', onTap: _clear),
              _Key(label: '0', onTap: () => _tapDigit(0)),
              _Key(icon: Icons.backspace_outlined, onTap: _backspace),
            ],
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(24, 8, 24, 24),
          child: SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              onPressed: _cents > 0 ? () => widget.onConfirm(_cents) : null,
              icon: const Icon(Icons.center_focus_strong),
              label: Text(widget.confirmLabel),
              style: FilledButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 18),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _Key extends StatelessWidget {
  const _Key({this.label, this.icon, required this.onTap});

  final String? label;
  final IconData? icon;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.all(4),
        child: OutlinedButton(
          onPressed: onTap,
          style: OutlinedButton.styleFrom(shape: const RoundedRectangleBorder()),
          child: icon != null
              ? Icon(icon)
              : Text(label!, style: Theme.of(context).textTheme.headlineSmall),
        ),
      );
}
