import 'dart:io';

import '../core/api_client.dart';
import '../models/models.dart';

/// Auth: register, login, profile. This is the *app access* gate only.
class AuthService {
  AuthService(this._api);

  final ApiClient _api;

  Future<AppUser> register({
    required String fullName,
    required String email,
    required String password,
    String? phone,
  }) async {
    final data = await _api.postJson('/auth/register', {
      'full_name': fullName,
      'email': email,
      'password': password,
      if (phone != null && phone.isNotEmpty) 'phone': phone,
    }) as Map<String, dynamic>;
    await _api.saveToken(data['access_token'] as String);
    return AppUser.fromJson(data['user'] as Map<String, dynamic>);
  }

  Future<AppUser> login({required String email, required String password}) async {
    final data = await _api.postJson('/auth/login', {
      'email': email,
      'password': password,
    }) as Map<String, dynamic>;
    await _api.saveToken(data['access_token'] as String);
    return AppUser.fromJson(data['user'] as Map<String, dynamic>);
  }

  Future<AppUser> me() async {
    final data = await _api.get('/auth/me') as Map<String, dynamic>;
    return AppUser.fromMeJson(data);
  }

  Future<void> logout() => _api.clearToken();

  Future<bool> hasSession() => _api.hasToken();
}

/// Enrolment and identification, for either modality.
class BiometricService {
  BiometricService(this._api);

  final ApiClient _api;

  /// Enrol the **logged-in** user. Unlike [identify], this binds to the session.
  Future<void> enroll(Modality modality, File image) =>
      _api.postMultipart('/${modality.wire}/enroll', image: image);

  /// Enrol from a gallery of captures. Replaces any previous enrolment for the modality.
  ///
  /// Throws [ApiException] with code INSUFFICIENT_CAPTURES when too few passed the quality gates,
  /// in which case *nothing* was stored and the whole set has to be retaken.
  Future<EnrollResult> enrollGallery(Modality modality, List<File> images) async {
    final data = await _api.postMultipartImages(
      '/${modality.wire}/enroll',
      images: images,
    ) as Map<String, dynamic>;
    return EnrollResult.fromJson(data);
  }

  /// Run one capture through the quality gates without storing anything.
  ///
  /// Returns normally when the capture is usable; throws [ApiException] with code
  /// CAPTURE_REJECTED and a `reason` otherwise. Lets enrolment refuse a bad capture while the
  /// user can still see what they framed, instead of collecting the whole gallery blind.
  Future<void> checkCapture(Modality modality, File image) =>
      _api.postMultipart('/${modality.wire}/check', image: image);

  /// How many captures this modality wants, and what is already stored.
  Future<EnrollStatus> status(Modality modality) async {
    final data = await _api.get('/${modality.wire}/status') as Map<String, dynamic>;
    return EnrollStatus.fromJson(data);
  }

  Future<void> revoke(Modality modality) => _api.delete('/${modality.wire}/enroll');

  /// 1:N search. Returns whoever the biometric points to, which is normally *not* the caller.
  /// Used for the "who is this?" preview; the till uses [PaymentService.charge] instead, which
  /// identifies and charges in one call so the two cannot drift apart.
  Future<MatchResult> identify(Modality modality, File image) async {
    final data = await _api.postMultipart('/${modality.wire}/verify', image: image)
        as Map<String, dynamic>;
    return MatchResult.fromJson(data);
  }
}

/// Card setup and the point-of-sale charge.
class PaymentService {
  PaymentService(this._api);

  final ApiClient _api;

  Future<SetupIntentInfo> createSetupIntent() async {
    final data = await _api.postJson('/payment/setup-intent', {}) as Map<String, dynamic>;
    return SetupIntentInfo.fromJson(data);
  }

  /// Persist the card after the provider's sheet succeeds.
  ///
  /// With the mock provider the app sends an empty body and the backend synthesises a test card.
  /// With Stripe the app passes the payment-method id returned by the payment sheet.
  Future<void> confirmCard({String? paymentMethodId, String? brand, String? last4}) =>
      _api.postJson('/payment/confirm-card', {
        if (paymentMethodId != null) 'payment_method_id': paymentMethodId,
        if (brand != null) 'brand': brand,
        if (last4 != null) 'last4': last4,
      });

  /// Identify the customer from the scan and charge them. The seller is the logged-in user.
  ///
  /// Throws [ApiException] with code NO_MATCH (404), AMBIGUOUS (409), NO_PAYMENT_METHOD (402)
  /// or CHARGE_DECLINED (402).
  Future<ChargeReceipt> charge({
    required Modality modality,
    required int amountCents,
    required File image,
    String currency = 'eur',
  }) async {
    final data = await _api.postMultipart(
      '/payment/charge',
      image: image,
      fields: {
        'modality': modality.wire,
        'amount_cents': amountCents,
        'currency': currency,
      },
    ) as Map<String, dynamic>;
    return ChargeReceipt.fromJson(data);
  }

  /// [role] is "all", "payer" or "seller".
  Future<List<TransactionSummary>> history({String role = 'all'}) async {
    final data = await _api.get('/payment/history', query: {'role': role}) as List;
    return data
        .map((e) => TransactionSummary.fromJson(e as Map<String, dynamic>))
        .toList(growable: false);
  }
}

/// AI Assistant, Merchant verification, and Security checks.
class AgentService {
  AgentService(this._api);

  final ApiClient _api;

  /// Post a prompt to the Master Router Agent (/agents/chat)
  Future<Map<String, dynamic>> chat(String prompt, {Map<String, dynamic>? params}) async {
    final data = await _api.postJson('/agents/chat', {
      'prompt': prompt,
      if (params != null) 'params': params,
    }) as Map<String, dynamic>;
    return data;
  }

  /// Direct merchant site risk check (/agents/merchant-check)
  Future<Map<String, dynamic>> checkMerchant(String url) async {
    final data = await _api.postJson('/agents/merchant-check', {
      'url': url,
    }) as Map<String, dynamic>;
    return data;
  }
}

