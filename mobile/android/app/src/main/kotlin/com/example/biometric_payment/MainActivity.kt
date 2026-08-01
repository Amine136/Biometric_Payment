package com.example.biometric_payment

import io.flutter.embedding.android.FlutterFragmentActivity

// FlutterFragmentActivity, not FlutterActivity: flutter_stripe presents its card sheet as a
// fragment and crashes at runtime on a plain FlutterActivity.
class MainActivity : FlutterFragmentActivity()
