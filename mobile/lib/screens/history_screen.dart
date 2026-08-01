import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:intl/intl.dart';

import '../models/models.dart';
import '../state/providers.dart';

/// Two tabs, because one account can be on either side of a sale: it pays when a shop scans it,
/// and it sells when it scans someone else.
class HistoryScreen extends ConsumerWidget {
  const HistoryScreen({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    return DefaultTabController(
      length: 2,
      child: Scaffold(
        appBar: AppBar(
          title: const Text('History'),
          bottom: const TabBar(
            tabs: [
              Tab(text: 'My purchases'),
              Tab(text: 'My sales'),
            ],
          ),
        ),
        body: const TabBarView(
          children: [
            _TransactionList(role: 'payer'),
            _TransactionList(role: 'seller'),
          ],
        ),
      ),
    );
  }
}

class _TransactionList extends ConsumerWidget {
  const _TransactionList({required this.role});

  final String role;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final async = ref.watch(historyProvider(role));

    return async.when(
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
                onPressed: () => ref.invalidate(historyProvider(role)),
                child: const Text('Retry'),
              ),
            ],
          ),
        ),
      ),
      data: (items) {
        if (items.isEmpty) {
          return Center(
            child: Text(
              role == 'payer' ? 'You have not paid anywhere yet.' : 'You have made no sales yet.',
              style: Theme.of(context).textTheme.bodyMedium,
            ),
          );
        }
        return RefreshIndicator(
          onRefresh: () async => ref.invalidate(historyProvider(role)),
          child: ListView.separated(
            itemCount: items.length,
            separatorBuilder: (_, __) => const Divider(height: 1),
            itemBuilder: (context, i) => _Tile(transaction: items[i]),
          ),
        );
      },
    );
  }
}

class _Tile extends StatelessWidget {
  const _Tile({required this.transaction});

  final TransactionSummary transaction;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final succeeded = transaction.status == 'succeeded';
    final sign = transaction.isPayer ? '−' : '+';

    return ListTile(
      leading: CircleAvatar(
        child: Icon(
          transaction.modality == 'iris' ? Icons.remove_red_eye_outlined : Icons.back_hand_outlined,
          size: 20,
        ),
      ),
      title: Text(transaction.counterpartyName),
      subtitle: Text(
        '${DateFormat.yMMMd().add_Hm().format(transaction.createdAt)}'
        '${succeeded ? '' : ' • ${transaction.status}'}',
      ),
      trailing: Text(
        '$sign${formatAmount(transaction.amountCents, transaction.currency)}',
        style: theme.textTheme.titleMedium?.copyWith(
          color: succeeded
              ? (transaction.isPayer ? null : theme.colorScheme.primary)
              : theme.colorScheme.error,
          decoration: succeeded ? null : TextDecoration.lineThrough,
        ),
      ),
    );
  }
}
