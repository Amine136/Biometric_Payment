import 'package:biometric_payment/core/api_client.dart';
import 'package:biometric_payment/models/models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('CaptureReject', () {
    test('every backend reason maps to specific guidance', () {
      // These strings are the palm model's quality-gate names. If the backend adds one and this
      // list is not updated, the app silently falls back to generic advice.
      const fromBackend = [
        'no_hand_detected',
        'no_border_anchor',
        'palm_too_small',
        'too_much_background',
      ];

      for (final wire in fromBackend) {
        final reject = CaptureReject.fromWire(wire);
        expect(reject, isNot(CaptureReject.unknown), reason: '$wire has no mapping');
        expect(reject.guidance, isNotEmpty);
        expect(reject.title, isNotEmpty);
      }
    });

    test('an unrecognised reason degrades to generic advice rather than throwing', () {
      expect(CaptureReject.fromWire('something_new'), CaptureReject.unknown);
      expect(CaptureReject.fromWire(null), CaptureReject.unknown);
    });

    test('the two hard preconditions are actually named in the guidance', () {
      // Both are inherited from the training data and neither is guessable, so the wording has to
      // state them outright -- a user shown "try again" repeats the same mistake.
      expect(
        CaptureReject.noBorderAnchor.guidance.toLowerCase(),
        contains('bottom edge'),
      );
      expect(
        CaptureReject.noHandDetected.guidance.toLowerCase(),
        contains('background'),
      );
    });
  });

  group('EnrollStatus', () {
    test('reads the capture counts the backend dictates', () {
      final status = EnrollStatus.fromJson({
        'modality': 'palm',
        'enrolled': true,
        'gallery_size': 5,
        'expected_captures': 5,
        'min_usable_captures': 3,
      });

      expect(status.enrolled, isTrue);
      expect(status.gallerySize, 5);
      expect(status.expectedCaptures, 5);
      expect(status.minUsableCaptures, 3);
    });

    test('defaults to single capture when the server omits the counts', () {
      final status = EnrollStatus.fromJson({'modality': 'iris', 'enrolled': false});

      expect(status.expectedCaptures, 1);
      expect(status.minUsableCaptures, 1);
    });
  });

  group('EnrollResult', () {
    test('surfaces captures that were rejected even when enrolment succeeded', () {
      final result = EnrollResult.fromJson({
        'gallery_size': 3,
        'submitted': 5,
        'model_version': 'palm-resnet18-arcface-d512:palm_arcface.pt',
        'rejected': [
          {'index': 0, 'reason': 'palm_too_small', 'message': 'x'},
          {'index': 3, 'reason': 'no_border_anchor', 'message': 'y'},
        ],
      });

      expect(result.gallerySize, 3);
      expect(result.submitted, 5);
      expect(result.rejected.map((r) => r.index), [0, 3]);
      expect(result.rejected.first.reason, CaptureReject.palmTooSmall);
      expect(result.rejected.last.reason, CaptureReject.noBorderAnchor);
    });
  });

  group('ApiException', () {
    test('CAPTURE_REJECTED carries the reason through details', () {
      // The backend sends reason as its own field beside code, so the app can branch on the
      // specific gate rather than parsing the message.
      final error = ApiException(
        'Let the wrist and forearm run off the bottom edge.',
        code: 'CAPTURE_REJECTED',
        statusCode: 422,
        details: const {
          'code': 'CAPTURE_REJECTED',
          'reason': 'no_border_anchor',
          'message': 'Let the wrist and forearm run off the bottom edge.',
          'info': {'radius': 41.5},
        },
      );

      expect(error.code, 'CAPTURE_REJECTED');
      expect(
        CaptureReject.fromWire(error.details!['reason'] as String?),
        CaptureReject.noBorderAnchor,
      );
    });
  });
}
