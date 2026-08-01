import 'package:biometric_payment/core/server_address.dart';
import 'package:flutter_test/flutter_test.dart';

/// The point of [ServerAddress.normalise] is that a user typing only what they know -- the
/// laptop's IP -- gets a working base URL. These pin the shapes that must keep working.
void main() {
  const expected = 'http://10.212.94.135:8000/api/v1';

  test('a bare host gets the scheme, port and API path filled in', () {
    expect(ServerAddress.normalise('10.212.94.135'), expected);
  });

  test('host:port keeps the port', () {
    expect(ServerAddress.normalise('10.212.94.135:8000'), expected);
  });

  test('a non-default port is preserved', () {
    expect(ServerAddress.normalise('10.212.94.135:9000'),
        'http://10.212.94.135:9000/api/v1');
  });

  test('an origin gains the API path', () {
    expect(ServerAddress.normalise('http://10.212.94.135:8000'), expected);
  });

  test('an already complete URL is left alone', () {
    expect(ServerAddress.normalise(expected), expected);
  });

  test('surrounding whitespace and trailing slashes are tolerated', () {
    expect(ServerAddress.normalise('  http://10.212.94.135:8000/  '), expected);
  });

  test('hostnames work, not just IPs', () {
    expect(ServerAddress.normalise('localhost'), 'http://localhost:8000/api/v1');
  });

  test('https is not downgraded', () {
    expect(ServerAddress.normalise('https://pay.example.com'),
        'https://pay.example.com:8000/api/v1');
  });

  test('unusable input is rejected rather than saved', () {
    expect(ServerAddress.normalise(''), isNull);
    expect(ServerAddress.normalise('   '), isNull);
  });

  test('health lives at the origin, outside the versioned API', () {
    expect(ServerAddress.healthUrl(expected), 'http://10.212.94.135:8000/health');
  });

  test('describe shows just host:port for the UI', () {
    expect(ServerAddress.describe(expected), '10.212.94.135:8000');
  });
}
