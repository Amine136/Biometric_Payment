import 'dart:io';

import 'package:dio/dio.dart';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';

import 'config.dart';

/// A failure carrying the backend's machine-readable reason code.
///
/// The API raises `HTTPException(detail={"code": ..., "message": ...})`, so the code sits at
/// `data['detail']['code']`, not at the top level. The payment screens branch on [code] to tell
/// NO_MATCH from AMBIGUOUS from NO_PAYMENT_METHOD, which are three very different things to
/// show a seller.
class ApiException implements Exception {
  ApiException(this.message, {this.code, this.statusCode, this.details});

  final String message;
  final String? code;
  final int? statusCode;
  final Map<String, dynamic>? details;

  bool get isUnauthorized => statusCode == 401;

  @override
  String toString() => message;

  factory ApiException.fromDio(DioException error) {
    if (error.type == DioExceptionType.connectionTimeout ||
        error.type == DioExceptionType.receiveTimeout ||
        error.type == DioExceptionType.connectionError) {
      return ApiException(
        'Cannot reach the server. Check that the backend is running, then tap "Server" on the '
        'sign-in screen and confirm the address matches the machine it runs on.',
        code: 'NETWORK',
      );
    }

    final status = error.response?.statusCode;
    final data = error.response?.data;

    if (data is Map) {
      final detail = data['detail'];

      // Structured error: detail is an object with a code.
      if (detail is Map) {
        return ApiException(
          (detail['message'] ?? 'Request failed').toString(),
          code: detail['code']?.toString(),
          statusCode: status,
          details: Map<String, dynamic>.from(detail),
        );
      }

      // Plain string detail (HTTPException(status, "message")).
      if (detail is String) {
        return ApiException(detail, statusCode: status);
      }

      // FastAPI validation error: detail is a list of field errors.
      if (detail is List && detail.isNotEmpty) {
        final first = detail.first;
        final message = first is Map ? (first['msg'] ?? 'Invalid input') : 'Invalid input';
        return ApiException(message.toString(), code: 'VALIDATION', statusCode: status);
      }
    }

    return ApiException(
      error.message ?? 'Request failed',
      statusCode: status,
    );
  }
}

/// Dio wrapper: attaches the bearer token, unwraps errors into [ApiException].
class ApiClient {
  ApiClient({String? baseUrl, FlutterSecureStorage? storage, Dio? dio})
      : _storage = storage ?? const FlutterSecureStorage(),
        _dio = dio ??
            Dio(BaseOptions(
              // Supplied by serverAddressProvider, which prefers the address saved on the device
              // over the compiled-in default -- see core/server_address.dart.
              baseUrl: baseUrl ?? AppConfig.apiBaseUrl,
              connectTimeout: const Duration(seconds: 15),
              receiveTimeout: const Duration(seconds: 30),
              // Uploads and biometric matching can be slower than a plain JSON call.
              sendTimeout: const Duration(seconds: 30),
            )) {
    _dio.interceptors.add(
      InterceptorsWrapper(
        onRequest: (options, handler) async {
          final token = await _readToken();
          if (token != null) {
            options.headers['Authorization'] = 'Bearer $token';
          }
          handler.next(options);
        },
      ),
    );
  }

  static const _tokenKey = 'access_token';

  final Dio _dio;
  final FlutterSecureStorage _storage;
  String? _cachedToken;

  Future<String?> _readToken() async {
    _cachedToken ??= await _storage.read(key: _tokenKey);
    return _cachedToken;
  }

  Future<void> saveToken(String token) async {
    _cachedToken = token;
    await _storage.write(key: _tokenKey, value: token);
  }

  Future<void> clearToken() async {
    _cachedToken = null;
    await _storage.delete(key: _tokenKey);
  }

  Future<bool> hasToken() async => (await _readToken()) != null;

  Future<dynamic> get(String path, {Map<String, dynamic>? query}) =>
      _send(() => _dio.get(path, queryParameters: query));

  Future<dynamic> postJson(String path, Map<String, dynamic> body) =>
      _send(() => _dio.post(path, data: body));

  Future<dynamic> delete(String path) => _send(() => _dio.delete(path));

  /// Multipart upload. The biometric and charge endpoints are `multipart/form-data`, never JSON:
  /// they take an image file alongside plain form fields.
  Future<dynamic> postMultipart(
    String path, {
    required File image,
    Map<String, dynamic> fields = const {},
  }) async {
    final form = FormData.fromMap({
      // Stringified: some Dio versions reject non-String scalar field values, and every charge
      // sends `amount_cents` as an int. The backend parses these back via Form(...) anyway.
      for (final entry in fields.entries) entry.key: entry.value.toString(),
      'image': await MultipartFile.fromFile(image.path, filename: 'capture.jpg'),
    });
    return _send(() => _dio.post(path, data: form));
  }

  /// Multipart upload of several captures under a repeated `images` field.
  ///
  /// Palm enrolment sends a gallery, not one shot: the model is calibrated on five captures scored
  /// best-of-K. The field is repeated rather than indexed (`images`, not `images[0]`) because that
  /// is what FastAPI's `list[UploadFile]` binds to.
  Future<dynamic> postMultipartImages(
    String path, {
    required List<File> images,
    Map<String, dynamic> fields = const {},
  }) async {
    final form = FormData();
    for (final entry in fields.entries) {
      form.fields.add(MapEntry(entry.key, entry.value.toString()));
    }
    for (var i = 0; i < images.length; i++) {
      form.files.add(MapEntry(
        'images',
        await MultipartFile.fromFile(images[i].path, filename: 'capture$i.jpg'),
      ));
    }
    return _send(() => _dio.post(path, data: form));
  }

  Future<dynamic> _send(Future<Response<dynamic>> Function() request) async {
    try {
      final response = await request();
      return response.data;
    } on DioException catch (error) {
      throw ApiException.fromDio(error);
    }
  }
}
