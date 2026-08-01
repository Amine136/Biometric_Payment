import 'package:biometric_payment/models/models.dart';
import 'package:biometric_payment/widgets/amount_keypad.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

/// The keypad is the one piece of app logic with no network in it, so it is worth testing
/// directly: digits accumulate from the right, and the seller must not be able to start a scan
/// for a zero amount.
void main() {
  Future<void> pumpKeypad(WidgetTester tester, void Function(int) onConfirm) async {
    // The default 800x600 test surface clips the lower keypad rows, so the bottom keys are
    // never laid out and taps miss them. Use a phone-shaped viewport instead.
    tester.view.physicalSize = const Size(400, 900);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(body: AmountKeypad(onConfirm: onConfirm)),
      ),
    );
  }

  testWidgets('digits accumulate from the right', (tester) async {
    await pumpKeypad(tester, (_) {});

    // 2, 5, 0, 0 -> 25.00
    for (final digit in ['2', '5', '0', '0']) {
      await tester.tap(find.widgetWithText(OutlinedButton, digit));
      await tester.pump();
    }

    expect(find.text('€25.00'), findsOneWidget);
  });

  testWidgets('confirm is disabled at zero and enabled once an amount is keyed', (tester) async {
    int? confirmed;
    await pumpKeypad(tester, (cents) => confirmed = cents);

    final confirmButton = find.byType(FilledButton);
    expect(tester.widget<FilledButton>(confirmButton).onPressed, isNull);

    await tester.tap(find.widgetWithText(OutlinedButton, '7'));
    await tester.pump();
    await tester.tap(confirmButton);
    await tester.pump();

    expect(confirmed, 7); // a single 7 means seven cents, not seven euros
  });

  testWidgets('C clears the amount', (tester) async {
    await pumpKeypad(tester, (_) {});

    await tester.tap(find.widgetWithText(OutlinedButton, '9'));
    await tester.pump();
    await tester.tap(find.widgetWithText(OutlinedButton, 'C'));
    await tester.pump();

    expect(find.text('€0.00'), findsOneWidget);
  });

  test('formatAmount renders the currency symbol', () {
    expect(formatAmount(2500, 'eur'), '€25.00');
    expect(formatAmount(199, 'usd'), '\$1.99');
    expect(formatAmount(500, 'tnd'), 'TND 5.00');
  });

  test('MatchResult reads the nested user object the API returns', () {
    final result = MatchResult.fromJson({
      'outcome': 'MATCHED',
      'matched': true,
      'similarity': 0.97,
      'threshold': 0.92,
      'runner_up_similarity': 0.11,
      'user': {'id': 3, 'full_name': 'Alice', 'has_payment_method': true},
    });

    expect(result.matched, isTrue);
    expect(result.userId, 3);
    expect(result.fullName, 'Alice');
    expect(result.confidence, greaterThan(0));
  });
}
