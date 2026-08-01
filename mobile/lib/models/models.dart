/// Response models. Field names mirror backend/app/schemas.py exactly -- if one drifts, the
/// screen silently shows null instead of failing loudly, so they are kept together in one file.
library;

class AppUser {
  AppUser({
    required this.id,
    required this.fullName,
    required this.email,
    this.phone,
    this.hasPaymentMethod = false,
    this.cardBrand,
    this.cardLast4,
    this.enrolledIris = false,
    this.enrolledPalm = false,
  });

  final int id;
  final String fullName;
  final String email;
  final String? phone;
  final bool hasPaymentMethod;
  final String? cardBrand;
  final String? cardLast4;
  final bool enrolledIris;
  final bool enrolledPalm;

  /// `/auth/register` and `/auth/login` return the short UserOut shape.
  factory AppUser.fromJson(Map<String, dynamic> json) => AppUser(
        id: json['id'] as int,
        fullName: json['full_name'] as String,
        email: json['email'] as String,
        phone: json['phone'] as String?,
      );

  /// `/auth/me` returns MeOut: UserOut plus card and enrolment state.
  factory AppUser.fromMeJson(Map<String, dynamic> json) {
    final card = (json['card'] ?? const {}) as Map;
    final enrolled = (json['enrolled'] ?? const {}) as Map;
    return AppUser(
      id: json['id'] as int,
      fullName: json['full_name'] as String,
      email: json['email'] as String,
      phone: json['phone'] as String?,
      hasPaymentMethod: json['has_payment_method'] as bool? ?? false,
      cardBrand: card['brand'] as String?,
      cardLast4: card['last4'] as String?,
      enrolledIris: enrolled['iris'] as bool? ?? false,
      enrolledPalm: enrolled['palm'] as bool? ?? false,
    );
  }

  bool isEnrolled(Modality modality) =>
      modality == Modality.iris ? enrolledIris : enrolledPalm;

  String get cardLabel =>
      hasPaymentMethod ? '${cardBrand ?? 'card'} •••• ${cardLast4 ?? '????'}' : 'No card on file';
}

enum Modality {
  iris('iris', 'Iris'),
  palm('palm', 'Palmprint');

  const Modality(this.wire, this.label);

  /// The exact string the API expects in the URL prefix and the `modality` form field.
  final String wire;
  final String label;
}

/// Why one capture could not be turned into a template.
///
/// The backend's `reason` strings come straight from the quality gates -- the palm model's own, and
/// the iris ROI's. They are mapped to guidance rather than shown raw, because each one has a
/// specific fix. An unrecognised wire value falls back to [unknown] rather than throwing, so a
/// server that grows a new gate does not break an app that predates it.
enum CaptureReject {
  noHandDetected(
    'no_hand_detected',
    'No hand found',
    'Use a plain, bright background — a white wall or a sheet of paper. A dark or cluttered '
        'background stops the hand being found at all.',
  ),
  noBorderAnchor(
    'no_border_anchor',
    'Let your wrist leave the frame',
    'Your forearm has to run off the bottom edge of the picture. That is how the scanner tells '
        'which end is fingers and which is wrist.',
  ),
  palmTooSmall(
    'palm_too_small',
    'Move your hand closer',
    'The palm is too small in the frame. Bring your hand nearer the camera so it roughly fills '
        'the guide.',
  ),
  tooMuchBackground(
    'too_much_background',
    'Fill the frame with your palm',
    'Too much of the picture is background. Centre the open palm and move closer.',
  ),
  darkObjectDetected(
    'dark_object_detected',
    'Something dark is in the picture',
    'The scanner found something much darker than a hand — a keyboard, a table, a dark cloth. '
        'Take everything dark out of the picture and use a plain bright background.',
  ),
  noFingerStructure(
    'no_finger_structure',
    'Spread your fingers',
    'No fingers were found in the shape that was detected. Open your hand with the fingers apart '
        'and fully inside the picture, against a plain bright background.',
  ),
  forearmNotPalm(
    'forearm_not_palm',
    'Show less of your arm',
    'The scanner framed your wrist instead of your palm. Move so that only a short stub of wrist '
        'crosses the bottom edge, with the palm filling the guide.',
  ),
  // --- iris gates (app/services/iris_roi.py) -------------------------------
  noIrisFound(
    'no_iris_found',
    'No eye found',
    'Line one eye up inside the circle so it fills the guide, then hold still. Only the middle of '
        'the picture is searched.',
  ),
  notAnIris(
    'not_an_iris',
    'That did not look like an eye',
    'Line up one eye inside the circle, with the coloured part of the eye filling it. Do not '
        'capture a whole face.',
  ),
  irisTooSmall(
    'iris_too_small',
    'Move the camera closer',
    'The eye is too small in the picture for its pattern to be readable. Bring the camera nearer '
        'until the eye fills the circle.',
  ),
  irisClipped(
    'iris_clipped',
    'Centre the eye',
    'The eye is too close to the edge of the picture. Move it into the middle of the circle.',
  ),
  outOfFocus(
    'out_of_focus',
    'The eye is blurred',
    'Hold the phone steady, move back slightly, and let the camera focus before capturing.',
  ),
  unknown(
    'unknown',
    'Capture unusable',
    'Try again, following the guidance on screen for this scan.',
  );

  const CaptureReject(this.wire, this.title, this.guidance);

  final String wire;
  final String title;
  final String guidance;

  static CaptureReject fromWire(String? wire) => values.firstWhere(
        (r) => r.wire == wire,
        orElse: () => unknown,
      );
}

/// One capture the backend refused, with its position in the batch that was sent.
class RejectedCapture {
  RejectedCapture({required this.index, required this.reason});

  final int index;
  final CaptureReject reason;

  factory RejectedCapture.fromJson(Map<String, dynamic> json) => RejectedCapture(
        index: json['index'] as int? ?? 0,
        reason: CaptureReject.fromWire(json['reason'] as String?),
      );
}

/// How many captures a modality wants, and how many are already stored.
///
/// Read from the backend rather than hardcoded: palm wants a five-capture gallery because that is
/// how its model was calibrated, and that number lives in the server's config.
class EnrollStatus {
  EnrollStatus({
    required this.enrolled,
    required this.gallerySize,
    required this.expectedCaptures,
    required this.minUsableCaptures,
  });

  final bool enrolled;
  final int gallerySize;
  final int expectedCaptures;
  final int minUsableCaptures;

  factory EnrollStatus.fromJson(Map<String, dynamic> json) => EnrollStatus(
        enrolled: json['enrolled'] as bool? ?? false,
        gallerySize: json['gallery_size'] as int? ?? 0,
        expectedCaptures: json['expected_captures'] as int? ?? 1,
        minUsableCaptures: json['min_usable_captures'] as int? ?? 1,
      );
}

/// Outcome of an enrolment. Some captures can be rejected and the enrolment still succeed, as long
/// as enough passed -- the user is told either way, so a marginal technique surfaces here rather
/// than as a failed sale later.
class EnrollResult {
  EnrollResult({
    required this.gallerySize,
    required this.submitted,
    required this.rejected,
    required this.modelVersion,
  });

  final int gallerySize;
  final int submitted;
  final List<RejectedCapture> rejected;
  final String modelVersion;

  factory EnrollResult.fromJson(Map<String, dynamic> json) => EnrollResult(
        gallerySize: json['gallery_size'] as int? ?? 1,
        submitted: json['submitted'] as int? ?? 1,
        rejected: ((json['rejected'] ?? const []) as List)
            .map((e) => RejectedCapture.fromJson(e as Map<String, dynamic>))
            .toList(growable: false),
        modelVersion: json['model_version'] as String? ?? 'unknown',
      );
}

/// Result of a 1:N identification. `user` is whoever the *scan* points to -- not the caller.
class MatchResult {
  MatchResult({
    required this.outcome,
    required this.matched,
    required this.similarity,
    required this.threshold,
    this.userId,
    this.fullName,
    this.hasPaymentMethod = false,
    this.runnerUpSimilarity,
  });

  final String outcome; // MATCHED | NO_MATCH | AMBIGUOUS
  final bool matched;
  final double similarity;
  final double threshold;
  final int? userId;
  final String? fullName;
  final bool hasPaymentMethod;
  final double? runnerUpSimilarity;

  factory MatchResult.fromJson(Map<String, dynamic> json) {
    final user = json['user'] as Map?;
    return MatchResult(
      outcome: json['outcome'] as String,
      matched: json['matched'] as bool? ?? false,
      similarity: (json['similarity'] as num?)?.toDouble() ?? 0,
      threshold: (json['threshold'] as num?)?.toDouble() ?? 0,
      userId: user?['id'] as int?,
      fullName: user?['full_name'] as String?,
      hasPaymentMethod: user?['has_payment_method'] as bool? ?? false,
      runnerUpSimilarity: (json['runner_up_similarity'] as num?)?.toDouble(),
    );
  }

  /// 0..1, how far past the threshold the match sits. Shown to the seller as a confidence bar.
  double get confidence {
    if (threshold >= 1) return matched ? 1 : 0;
    return ((similarity - threshold) / (1 - threshold)).clamp(0, 1).toDouble();
  }
}

class ChargeReceipt {
  ChargeReceipt({
    required this.transactionId,
    required this.status,
    required this.amountCents,
    required this.currency,
    required this.modality,
    required this.similarity,
    required this.payerName,
    required this.payerId,
    required this.sellerId,
    this.cardBrand,
    this.cardLast4,
    this.providerPaymentId,
  });

  final int transactionId;
  final String status;
  final int amountCents;
  final String currency;
  final String modality;
  final double similarity;
  final String payerName;
  final int payerId;
  final int sellerId;
  final String? cardBrand;
  final String? cardLast4;
  final String? providerPaymentId;

  factory ChargeReceipt.fromJson(Map<String, dynamic> json) {
    final payer = (json['payer'] ?? const {}) as Map;
    final card = (json['card'] ?? const {}) as Map;
    return ChargeReceipt(
      transactionId: json['transaction_id'] as int,
      status: json['status'] as String,
      amountCents: json['amount_cents'] as int,
      currency: json['currency'] as String,
      modality: json['modality'] as String,
      similarity: (json['similarity'] as num?)?.toDouble() ?? 0,
      payerName: payer['full_name'] as String? ?? 'Unknown',
      payerId: payer['id'] as int? ?? 0,
      sellerId: json['seller_id'] as int? ?? 0,
      cardBrand: card['brand'] as String?,
      cardLast4: card['last4'] as String?,
      providerPaymentId: json['provider_payment_id'] as String?,
    );
  }
}

class TransactionSummary {
  TransactionSummary({
    required this.id,
    required this.role,
    required this.counterpartyName,
    required this.amountCents,
    required this.currency,
    required this.modality,
    required this.status,
    required this.createdAt,
  });

  final int id;
  final String role; // "payer" | "seller"
  final String counterpartyName;
  final int amountCents;
  final String currency;
  final String modality;
  final String status;
  final DateTime createdAt;

  bool get isPayer => role == 'payer';

  factory TransactionSummary.fromJson(Map<String, dynamic> json) => TransactionSummary(
        id: json['id'] as int,
        role: json['role'] as String,
        counterpartyName: json['counterparty_name'] as String,
        amountCents: json['amount_cents'] as int,
        currency: json['currency'] as String,
        modality: json['modality_used'] as String,
        status: json['status'] as String,
        createdAt: DateTime.parse(json['created_at'] as String).toLocal(),
      );
}

class SetupIntentInfo {
  SetupIntentInfo({required this.provider, required this.clientSecret, required this.customerId});

  final String provider;
  final String clientSecret;
  final String customerId;

  bool get isMock => provider == 'mock';

  factory SetupIntentInfo.fromJson(Map<String, dynamic> json) => SetupIntentInfo(
        provider: json['provider'] as String,
        clientSecret: json['client_secret'] as String,
        customerId: json['customer_id'] as String,
      );
}

String formatAmount(int cents, String currency) {
  final symbol = switch (currency.toLowerCase()) {
    'eur' => '€',
    'usd' => '\$',
    'gbp' => '£',
    _ => '${currency.toUpperCase()} ',
  };
  return '$symbol${(cents / 100).toStringAsFixed(2)}';
}
