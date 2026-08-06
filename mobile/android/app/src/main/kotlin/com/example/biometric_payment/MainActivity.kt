package com.example.biometric_payment

import android.view.KeyEvent
import io.flutter.embedding.android.FlutterFragmentActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

// FlutterFragmentActivity, not FlutterActivity: flutter_stripe presents its card sheet as a
// fragment and crashes at runtime on a plain FlutterActivity.
class MainActivity : FlutterFragmentActivity() {
    private var channel: MethodChannel? = null

    // Only the capture screen wants the volume keys; everywhere else in the app they must still
    // change the volume. Dart raises this while a CaptureCamera is mounted and lowers it on dispose.
    private var intercepting = false

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        channel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL).apply {
            setMethodCallHandler { call, result ->
                when (call.method) {
                    "setIntercepting" -> {
                        intercepting = call.arguments as? Boolean ?: false
                        result.success(null)
                    }
                    else -> result.notImplemented()
                }
            }
        }
    }

    override fun cleanUpFlutterEngine(flutterEngine: FlutterEngine) {
        channel?.setMethodCallHandler(null)
        channel = null
        intercepting = false
        super.cleanUpFlutterEngine(flutterEngine)
    }

    // dispatchKeyEvent, not onKeyDown: onKeyDown runs only if Flutter's keyboard manager has not
    // already consumed the event, whereas this runs ahead of both that and the window's own volume
    // handling -- which is what lets a press take the photo without the volume HUD sliding over the
    // preview at the moment the shot is being framed.
    override fun dispatchKeyEvent(event: KeyEvent): Boolean {
        val isVolume = event.keyCode == KeyEvent.KEYCODE_VOLUME_UP ||
            event.keyCode == KeyEvent.KEYCODE_VOLUME_DOWN
        if (!intercepting || !isVolume) return super.dispatchKeyEvent(event)

        // One shot per physical press: repeatCount > 0 is the key auto-repeating while held down,
        // and ACTION_UP is swallowed rather than handled so a long press cannot leak out to the
        // volume stream after the capture has already fired.
        if (event.action == KeyEvent.ACTION_DOWN && event.repeatCount == 0) {
            channel?.invokeMethod("shutter", null)
        }
        return true
    }

    private companion object {
        const val CHANNEL = "biometric_payment/volume_shutter"
    }
}
