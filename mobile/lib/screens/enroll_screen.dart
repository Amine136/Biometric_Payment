import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:go_router/go_router.dart';

import '../core/api_client.dart';
import '../models/models.dart';
import '../state/providers.dart';
import '../widgets/capture_camera.dart';

/// Enrolment: collect the modality's captures -> upload -> (if no card yet) card setup.
///
/// The card step is chained on purpose. A customer enrolled without a card is identified
/// correctly at a till and then refused, which looks like a broken scanner rather than a missing
/// card, so the two are completed together.
///
/// Palm needs a *gallery*, not one shot: the model scores a scan against the best of a person's
/// captures, and it was calibrated on five. How many is read from the backend rather than
/// hardcoded, so the number lives in one place. Iris is still single-capture.
class EnrollScreen extends ConsumerStatefulWidget {
  const EnrollScreen({super.key, required this.modality});

  final Modality modality;

  @override
  ConsumerState<EnrollScreen> createState() => _EnrollScreenState();
}

class _EnrollScreenState extends ConsumerState<EnrollScreen> {
  bool _busy = false;
  final List<File> _captures = [];
  EnrollStatus? _status;
  String? _statusError;
  CaptureReject? _rejection;

  @override
  void initState() {
    super.initState();
    _loadStatus();
  }

  Future<void> _loadStatus() async {
    try {
      final status = await ref.read(biometricServiceProvider).status(widget.modality);
      if (mounted) setState(() => _status = status);
    } on ApiException catch (e) {
      if (mounted) setState(() => _statusError = e.message);
    }
  }

  int get _required => _status?.expectedCaptures ?? 1;

  Future<void> _onCaptured(File image) async {
    // Check the capture before it counts. Collecting the whole gallery and reporting failures at
    // the end told the user which shots were bad only once they could no longer see what they had
    // framed, and a short gallery meant retaking all of them. Checking here costs one round trip
    // per capture (~130ms on a LAN) and means every stored capture is one the gates accepted.
    if (_required > 1 && !await _capturePasses(image)) return;

    _captures.add(image);
    if (_captures.length < _required) {
      setState(() => _rejection = null); // advance the "capture N of M" counter
      return;
    }
    await _submit();
  }

  /// True when the backend accepts the capture. On refusal the banner shows why and the counter
  /// stays put, so the next shot replaces this one rather than following it.
  Future<bool> _capturePasses(File image) async {
    setState(() => _busy = true);
    try {
      await ref.read(biometricServiceProvider).checkCapture(widget.modality, image);
      return true;
    } on ApiException catch (e) {
      final reasons = _rejectsFrom(e);
      if (mounted) {
        setState(() => _rejection = reasons.isEmpty ? CaptureReject.unknown : reasons.first);
      }
      return false;
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _submit() async {
    setState(() => _busy = true);
    try {
      final result = _captures.length == 1
          ? await _enrollSingle()
          : await ref.read(biometricServiceProvider).enrollGallery(widget.modality, _captures);

      _captures.clear();
      _rejection = null;
      await ref.read(sessionProvider.notifier).refresh();
      if (!mounted) return;

      final user = ref.read(sessionProvider).value;
      final needsCard = user != null && !user.hasPaymentMethod;
      await _showSuccess(result, needsCard: needsCard);
      if (mounted && !needsCard) context.pop();
    } on ApiException catch (e) {
      _captures.clear();
      _rejection = null;
      if (!mounted) return;
      await _showFailure(e);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<EnrollResult> _enrollSingle() async {
    await ref.read(biometricServiceProvider).enroll(widget.modality, _captures.first);
    return EnrollResult(gallerySize: 1, submitted: 1, rejected: const [], modelVersion: '');
  }

  Future<void> _showSuccess(EnrollResult result, {required bool needsCard}) => showDialog<void>(
        context: context,
        builder: (context) => AlertDialog(
          icon: const Icon(Icons.check_circle_outline, size: 48),
          title: Text('${widget.modality.label} enrolled'),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                needsCard
                    ? 'Tills can now recognise you. One step left: add a card, otherwise payments '
                        'will be refused.'
                    : 'Tills can now recognise you and charge your card on file.',
              ),
              // Enrolment succeeded, but a marginal technique is worth flagging now rather than
              // letting it surface as a refused payment later.
              if (result.rejected.isNotEmpty) ...[
                const SizedBox(height: 16),
                Text(
                  '${result.gallerySize} of ${result.submitted} captures were usable.',
                  style: Theme.of(context).textTheme.labelLarge,
                ),
                const SizedBox(height: 6),
                Text(
                  result.rejected.first.reason.guidance,
                  style: Theme.of(context).textTheme.bodySmall,
                ),
                const SizedBox(height: 6),
                Text(
                  'Re-enrolling with better captures will make you easier to recognise.',
                  style: Theme.of(context).textTheme.bodySmall,
                ),
              ],
            ],
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(),
              child: const Text('Later'),
            ),
            if (needsCard)
              FilledButton(
                onPressed: () {
                  Navigator.of(context).pop();
                  context.pushReplacement('/card');
                },
                child: const Text('Add card'),
              ),
          ],
        ),
      );

  /// Capture failures get the specific fix, not a generic "enrolment failed".
  ///
  /// Every rejection reason has one concrete cause, and a user shown "try again" will usually
  /// repeat the same mistake -- the background and the wrist-off-edge rule are not guessable.
  Future<void> _showFailure(ApiException error) {
    final rejects = _rejectsFrom(error);
    final primary = rejects.isEmpty ? null : rejects.first;
    final isRetryable = primary != null || error.code == 'INSUFFICIENT_CAPTURES';

    return showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        icon: Icon(
          isRetryable ? Icons.replay_circle_filled_outlined : Icons.error_outline,
          size: 48,
        ),
        title: Text(primary?.title ?? 'Enrolment failed'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(primary?.guidance ?? error.message),
            if (error.code == 'INSUFFICIENT_CAPTURES') ...[
              const SizedBox(height: 12),
              Text(
                'Nothing was saved — all $_required captures need retaking.',
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ],
        ),
        actions: [
          TextButton(
            onPressed: () {
              Navigator.of(context).pop();
              if (mounted) context.pop();
            },
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('Try again'),
          ),
        ],
      ),
    );
  }

  /// Reasons can arrive from either shape: a single rejected capture (`CAPTURE_REJECTED`, with
  /// `reason` at the top of the detail) or a batch that fell short (`INSUFFICIENT_CAPTURES`, with a
  /// `rejected` list).
  List<CaptureReject> _rejectsFrom(ApiException error) {
    final details = error.details;
    if (details == null) return const [];

    if (details['reason'] != null) {
      return [CaptureReject.fromWire(details['reason'] as String?)];
    }
    final rejected = details['rejected'];
    if (rejected is List && rejected.isNotEmpty) {
      // Lead with the most common cause in the batch: that is the habit to correct.
      final counts = <CaptureReject, int>{};
      for (final entry in rejected) {
        if (entry is Map) {
          final reason = CaptureReject.fromWire(entry['reason'] as String?);
          counts[reason] = (counts[reason] ?? 0) + 1;
        }
      }
      final sorted = counts.entries.toList()..sort((a, b) => b.value.compareTo(a.value));
      return sorted.map((e) => e.key).toList(growable: false);
    }
    return const [];
  }

  @override
  Widget build(BuildContext context) {
    final title = 'Register my ${widget.modality.label.toLowerCase()}';

    if (_statusError != null) {
      return Scaffold(
        appBar: AppBar(title: Text(title)),
        body: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.cloud_off_outlined, size: 48),
                const SizedBox(height: 12),
                Text(_statusError!, textAlign: TextAlign.center),
                const SizedBox(height: 16),
                OutlinedButton(
                  onPressed: () {
                    setState(() => _statusError = null);
                    _loadStatus();
                  },
                  child: const Text('Try again'),
                ),
              ],
            ),
          ),
        ),
      );
    }

    if (_status == null) {
      return Scaffold(
        appBar: AppBar(title: Text(title)),
        body: const Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      appBar: AppBar(title: Text(title)),
      body: CaptureCamera(
        modality: widget.modality,
        busy: _busy,
        actionLabel: _required > 1 && _captures.length < _required - 1 ? 'Capture' : 'Enrol',
        progressLabel:
            _required > 1 ? 'Capture ${_captures.length + 1} of $_required' : null,
        rejection: _rejection,
        onCaptured: _onCaptured,
      ),
    );
  }
}
