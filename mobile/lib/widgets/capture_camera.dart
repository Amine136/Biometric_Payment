import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../models/models.dart';

/// Full-bleed camera preview with a modality-specific alignment guide.
///
/// Shared by all four biometric screens (enrol iris/palm, pay iris/palm). Only the guide shape
/// and the destination endpoint differ between them, so the capture itself lives here once.
class CaptureCamera extends StatefulWidget {
  const CaptureCamera({
    super.key,
    required this.modality,
    required this.onCaptured,
    this.actionLabel = 'Capture',
    this.busy = false,
    this.progressLabel,
    this.rejection,
  });

  final Modality modality;

  /// Shown above the guidance banner, e.g. "Capture 2 of 5", when a gallery is being collected.
  final String? progressLabel;

  /// The last capture was refused. Replaces the standing guidance with what actually went wrong,
  /// so the correction is visible while the user is still framing the same shot.
  final CaptureReject? rejection;

  /// Called with the captured still. The parent owns the upload and any error handling.
  final Future<void> Function(File image) onCaptured;

  final String actionLabel;

  /// While true the shutter is disabled and a progress indicator replaces it.
  final bool busy;

  @override
  State<CaptureCamera> createState() => _CaptureCameraState();
}

class _CaptureCameraState extends State<CaptureCamera> with WidgetsBindingObserver {
  CameraController? _controller;
  String? _error;
  bool _capturing = false;

  /// Which lens is in use. Starts at the modality's natural choice and can be flipped at runtime.
  ///
  /// The back camera matters for iris specifically: it has autofocus where the front camera is
  /// usually fixed-focus, and focus -- not resolution -- was the limit measured on 2026-08-01.
  /// The cost is that the guide ring is unusable on your own eye, since you cannot see the screen,
  /// so this is for someone else holding the phone.
  CameraLensDirection? _lens;
  List<CameraDescription> _cameras = const [];

  /// Torch (the LED held continuously on, not a capture-time flash).
  ///
  /// Front cameras almost never have an LED, and asking one for `FlashMode.torch` throws a
  /// CameraException that -- left uncaught -- takes the preview down with it. That is what happened
  /// on 2026-08-01 when the owner tried to switch the torch on and "the camera stopped". So the
  /// control is offered only on the back lens, every call is guarded, and a device that refuses
  /// once is remembered rather than asked again.
  bool _torchOn = false;
  bool _torchUnavailable = false;

  /// Either volume key also fires the shutter, matching every stock camera app.
  ///
  /// This is not a convenience. The back lens is the one worth using for iris -- it autofocuses
  /// where the front camera does not -- and with the screen facing away the user cannot see the
  /// button, let alone hit it without moving the phone. A key you can find by feel is the only
  /// shutter that works in that position, and not jogging the phone at the moment of capture is
  /// worth more than it sounds when focus is the measured limit.
  ///
  /// Android-only: `MainActivity` owns the key interception, and there is no iOS counterpart
  /// (volume-as-shutter needs private API there). The on-screen button remains the fallback.
  static const _volumeShutter = MethodChannel('biometric_payment/volume_shutter');

  /// Which state currently owns the channel handler, since a channel only has room for one.
  ///
  /// Going from one capture screen straight to another overlaps them: Flutter runs the incoming
  /// route's `initState` before the outgoing route is disposed, so an unconditional teardown would
  /// tear down the *new* screen's handler and leave the volume keys quietly dead -- on-screen
  /// button still working, nothing logged anywhere.
  static _CaptureCameraState? _shutterOwner;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _setUpCamera();
    _shutterOwner = this;
    _volumeShutter.setMethodCallHandler(_onNativeCall);
    _interceptVolumeKeys(true);
  }

  @override
  void dispose() {
    if (identical(_shutterOwner, this)) {
      _shutterOwner = null;
      // Release the keys before tearing down, or volume stays captured for the rest of the session.
      _interceptVolumeKeys(false);
      _volumeShutter.setMethodCallHandler(null);
    }
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    super.dispose();
  }

  Future<void> _interceptVolumeKeys(bool on) async {
    if (!Platform.isAndroid) return;
    try {
      await _volumeShutter.invokeMethod('setIntercepting', on);
    } on PlatformException catch (e) {
      debugPrint('capture: volume shutter unavailable (${e.code})');
    } on MissingPluginException {
      // Running against a build without the native half. The button still works.
      debugPrint('capture: no volume shutter on this build');
    }
  }

  Future<dynamic> _onNativeCall(MethodCall call) async {
    if (call.method != 'shutter') return null;
    if (!mounted) return null;
    // A result dialog or a pushed route can sit on top while this widget stays mounted, and a key
    // pressed by feel must not fire a capture at a screen the user is no longer looking at.
    if (!(ModalRoute.of(context)?.isCurrent ?? false)) return null;
    if (widget.busy) return null;
    await _capture();
    return null;
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) return;
    // Android releases the camera when the app is backgrounded; rebuild it on resume.
    if (state == AppLifecycleState.inactive) {
      controller.dispose();
      _controller = null;
    } else if (state == AppLifecycleState.resumed) {
      _setUpCamera();
    }
  }

  Future<void> _setUpCamera() async {
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        setState(() => _error = 'No camera available on this device.');
        return;
      }

      // An iris shot is taken of the person facing the phone; a palm is presented to the back
      // camera, which is also the sharper of the two. `_lens` overrides this once the user flips.
      _cameras = cameras;
      final wanted = _lens ??
          (widget.modality == Modality.iris
              ? CameraLensDirection.front
              : CameraLensDirection.back);
      final camera = cameras.firstWhere(
        (c) => c.lensDirection == wanted,
        orElse: () => cameras.first,
      );
      _lens = camera.lensDirection;

      // `high` is only 720p, and that -- not the lens -- was the resolution ceiling on every
      // capture up to 2026-08-01. At 720 wide a user who fills the guide ring gets a ~222 px iris
      // and one who frames as loosely as the retake session did gets ~110 px, i.e. barely at the
      // ISO/IEC 19794-6 100 px floor and never near its 200 px recommendation. Capturing larger
      // multiplies the iris pixel count without asking the user to hold the phone any closer --
      // and closer is the thing the front camera's fixed focus cannot do.
      //
      // Not every device can open every preset, and a camera that refuses to initialise is a
      // dead capture screen rather than a degraded one, so walk down until one works.
      final controller = await _openFirstWorking(camera, const [
        ResolutionPreset.max,
        ResolutionPreset.ultraHigh,
        ResolutionPreset.veryHigh,
        ResolutionPreset.high,
      ]);
      if (controller == null) {
        setState(() => _error = 'Could not open the camera at any resolution.');
        return;
      }
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() {
        _controller = controller;
        _torchOn = false; // a freshly opened controller always starts with the LED off
        _error = null;
      });
    } on CameraException catch (e) {
      setState(() => _error = e.description ?? 'Could not open the camera.');
    }
  }

  /// Whether this device offers a lens other than the one in use.
  bool get _canFlip =>
      _cameras.any((c) => c.lensDirection != _lens) && _lens != null;

  Future<void> _flipLens() async {
    final other = _cameras.firstWhere(
      (c) => c.lensDirection != _lens,
      orElse: () => _cameras.first,
    );
    final previous = _controller;
    setState(() {
      _controller = null; // drop the preview first: two open controllers can deadlock the camera
      _lens = other.lensDirection;
      // Torch state belongs to the controller being torn down, and the other lens may not have an
      // LED at all -- so forget both the setting and any previous refusal.
      _torchOn = false;
      _torchUnavailable = false;
    });
    await previous?.dispose();
    await _setUpCamera();
  }

  /// The torch is only worth offering on a lens that plausibly has an LED.
  bool get _canTorch =>
      _lens == CameraLensDirection.back &&
      !_torchUnavailable &&
      (_controller?.value.isInitialized ?? false);

  Future<void> _toggleTorch() async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) return;
    final wanted = !_torchOn;
    try {
      await controller.setFlashMode(wanted ? FlashMode.torch : FlashMode.off);
      if (mounted) setState(() => _torchOn = wanted);
    } on CameraException catch (e) {
      // Do NOT let this propagate: an unhandled failure here is what killed the preview before.
      if (!mounted) return;
      setState(() {
        _torchOn = false;
        _torchUnavailable = true;
      });
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('This camera has no torch (${e.code}).')),
      );
    }
  }

  /// Initialise `camera` at the best preset it accepts, or null if it accepts none.
  Future<CameraController?> _openFirstWorking(
    CameraDescription camera,
    List<ResolutionPreset> presets,
  ) async {
    for (final preset in presets) {
      final controller = CameraController(
        camera,
        preset,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.jpeg,
      );
      try {
        await controller.initialize();
        debugPrint('capture: opened ${camera.lensDirection.name} at $preset '
            '(${controller.value.previewSize})');
        return controller;
      } on CameraException catch (e) {
        debugPrint('capture: $preset unavailable (${e.code}), trying the next one down');
        await controller.dispose();
      }
    }
    return null;
  }

  Future<void> _capture() async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized || _capturing) return;

    setState(() => _capturing = true);
    try {
      final shot = await controller.takePicture();
      await widget.onCaptured(File(shot.path));
    } on CameraException catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text(e.description ?? 'Capture failed')),
        );
      }
    } finally {
      if (mounted) setState(() => _capturing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_error != null) {
      return _CameraError(message: _error!, onRetry: _setUpCamera);
    }

    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return const Center(child: CircularProgressIndicator());
    }

    final working = widget.busy || _capturing;

    return Stack(
      fit: StackFit.expand,
      children: [
        FittedBox(
          fit: BoxFit.cover,
          // BoxFit.cover scales the preview past the widget's bounds, and FittedBox does not
          // clip by default -- without this the preview paints over whatever sits above it
          // (on the till screen, the "scan to charge X" banner).
          clipBehavior: Clip.hardEdge,
          child: SizedBox(
            width: controller.value.previewSize?.height ?? 1,
            height: controller.value.previewSize?.width ?? 1,
            child: CameraPreview(controller),
          ),
        ),
        CustomPaint(painter: _GuidePainter(widget.modality)),
        Positioned(
          left: 12,
          right: 12,
          top: 24,
          child: Column(
            children: [
              if (widget.progressLabel != null) ...[
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                  decoration: BoxDecoration(
                    color: Colors.black.withAlpha(150),
                    borderRadius: BorderRadius.circular(20),
                  ),
                  child: Text(
                    widget.progressLabel!,
                    style: const TextStyle(
                      color: Colors.white,
                      fontWeight: FontWeight.w600,
                      letterSpacing: 0.5,
                    ),
                  ),
                ),
                const SizedBox(height: 8),
              ],
              if (widget.rejection != null)
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                  decoration: BoxDecoration(
                    color: const Color(0xFFB3261E).withAlpha(230),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: Column(
                    children: [
                      Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          const Icon(Icons.error_outline, color: Colors.white, size: 18),
                          const SizedBox(width: 8),
                          Flexible(
                            child: Text(
                              widget.rejection!.title,
                              style: const TextStyle(
                                color: Colors.white,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 6),
                      Text(
                        widget.rejection!.guidance,
                        textAlign: TextAlign.center,
                        style: const TextStyle(color: Colors.white, height: 1.35),
                      ),
                    ],
                  ),
                )
              else
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                  decoration: BoxDecoration(
                    color: Colors.black.withAlpha(150),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  // Both palm requirements are stated every time, because neither is guessable
                  // and both fail the capture outright rather than degrading it.
                  child: Text(
                    widget.modality == Modality.iris
                        ? 'Align the eye inside the circle'
                        : 'Open palm to the camera, against a plain BRIGHT background.\n'
                            'Let your wrist run off the bottom edge.',
                    textAlign: TextAlign.center,
                    style: const TextStyle(color: Colors.white, height: 1.35),
                  ),
                ),
            ],
          ),
        ),
        Positioned(
          left: 0,
          right: 0,
          bottom: 40,
          child: Center(
            child: working
                ? const CircularProgressIndicator(color: Colors.white)
                : Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      FilledButton.icon(
                        onPressed: _capture,
                        icon: const Icon(Icons.camera_alt),
                        label: Text(widget.actionLabel),
                        style: FilledButton.styleFrom(
                          padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 16),
                        ),
                      ),
                      // Nobody guesses at a hardware shutter, and the person who needs it most is
                      // the one who cannot see this line by the time they need it -- so it has to
                      // be read once, before the phone is turned around.
                      if (Platform.isAndroid) ...[
                        const SizedBox(height: 10),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
                          decoration: BoxDecoration(
                            color: Colors.black.withAlpha(150),
                            borderRadius: BorderRadius.circular(20),
                          ),
                          child: const Text(
                            'or press a volume key',
                            style: TextStyle(color: Colors.white, fontSize: 12),
                          ),
                        ),
                      ],
                    ],
                  ),
          ),
        ),
        // Lens switch. The back camera has autofocus where the front is usually fixed-focus, which
        // is worth reaching for on iris -- but the guide ring is unusable on your own eye once the
        // screen is facing away, so the label says which lens is live rather than just showing an
        // icon the user has to decode mid-capture.
        if (!working)
          Positioned(
            right: 12,
            bottom: 44,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                if (_canTorch) ...[
                  Tooltip(
                    message: _torchOn
                        ? 'Turn the light off'
                        : 'Light the eye — brighter, but adds a reflection on the iris',
                    child: FilledButton.tonalIcon(
                      onPressed: _toggleTorch,
                      icon: Icon(
                        _torchOn ? Icons.flashlight_on : Icons.flashlight_off,
                        size: 20,
                      ),
                      label: Text(_torchOn ? 'Light on' : 'Light'),
                      style: FilledButton.styleFrom(
                        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                        backgroundColor:
                            _torchOn ? Colors.amber.shade700 : Colors.black.withAlpha(140),
                        foregroundColor: Colors.white,
                      ),
                    ),
                  ),
                  const SizedBox(height: 10),
                ],
                if (_canFlip)
                  Tooltip(
                    message: _lens == CameraLensDirection.front
                        ? 'Switch to the back camera — sharper, but you cannot see the guide'
                        : 'Switch to the selfie camera',
                    child: FilledButton.tonalIcon(
                      onPressed: _flipLens,
                      icon: const Icon(Icons.flip_camera_ios, size: 20),
                      label: Text(_lens == CameraLensDirection.front ? 'Selfie' : 'Back'),
                      style: FilledButton.styleFrom(
                        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                        backgroundColor: Colors.black.withAlpha(140),
                        foregroundColor: Colors.white,
                      ),
                    ),
                  ),
              ],
            ),
          ),
      ],
    );
  }
}

/// Eye reticle for iris, hand outline for palm.
class _GuidePainter extends CustomPainter {
  _GuidePainter(this.modality);

  final Modality modality;

  @override
  void paint(Canvas canvas, Size size) {
    // Plain const colours rather than withOpacity/withValues: those two spellings swapped over
    // between Flutter 3.24 and 3.27 and this file should compile on either.
    final stroke = Paint()
      ..color = const Color(0xD9FFFFFF)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3;

    final scrim = Paint()..color = const Color(0x73000000);
    final center = Offset(size.width / 2, size.height / 2);

    final Path window;
    if (modality == Modality.iris) {
      final radius = size.width * 0.28;
      window = Path()..addOval(Rect.fromCircle(center: center, radius: radius));
      // Inner ring: roughly where the iris itself should sit.
      canvas.drawCircle(center, radius * 0.55, stroke..strokeWidth = 1.5);
    } else {
      // The palm guide runs off the bottom of the screen on purpose. The ROI step finds the wrist
      // by looking for which frame edge the hand touches, and rejects a hand floating entirely
      // inside the frame (`no_border_anchor`). A closed box centred in the preview would coach
      // exactly the framing that fails, so the guide is open at the bottom and the arm channel
      // continues past the edge.
      //
      // The channel is short on purpose, and it has to stay short. Border contact is all the ROI
      // needs; *how much* forearm follows is what decides whether the crop lands on the palm or on
      // the wrist crease, because roi.py hunts for the palm between 42% and 96% of the hand's
      // length below the fingertips. An earlier version of this guide gave the arm a third of the
      // frame and coached precisely the framing that trips `forearm_not_palm` -- live captures sat
      // at position 0.65-0.74 against a 0.75 ceiling. Palm large, wrist a stub.
      final rect = Rect.fromLTRB(
        size.width * 0.13,
        size.height * 0.08,
        size.width * 0.87,
        size.height * 0.80,
      );
      final armHalfWidth = size.width * 0.19;
      window = Path()
        ..addRRect(RRect.fromRectAndRadius(rect, const Radius.circular(28)))
        // Wrist/forearm channel, deliberately extending below `size.height`.
        ..addRect(Rect.fromLTRB(
          center.dx - armHalfWidth,
          rect.bottom - 24,
          center.dx + armHalfWidth,
          size.height + 8,
        ));

      // Arrows down the arm channel: "keep going, off the edge".
      final hint = Paint()
        ..color = const Color(0xD9FFFFFF)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5
        ..strokeCap = StrokeCap.round;
      for (var i = 0; i < 2; i++) {
        final y = size.height * 0.87 + i * (size.height * 0.05);
        final w = armHalfWidth * 0.42;
        canvas.drawLine(Offset(center.dx - w, y), Offset(center.dx, y + w * 0.7), hint);
        canvas.drawLine(Offset(center.dx + w, y), Offset(center.dx, y + w * 0.7), hint);
      }
    }

    // Darken everything outside the guide so the subject is framed, not guessed at.
    final overlay = Path.combine(
      PathOperation.difference,
      Path()..addRect(Offset.zero & size),
      window,
    );
    canvas.drawPath(overlay, scrim);
    canvas.drawPath(window, stroke..strokeWidth = 3);
  }

  @override
  bool shouldRepaint(covariant _GuidePainter oldDelegate) => oldDelegate.modality != modality;
}

class _CameraError extends StatelessWidget {
  const _CameraError({required this.message, required this.onRetry});

  final String message;
  final VoidCallback onRetry;

  @override
  Widget build(BuildContext context) => Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const Icon(Icons.no_photography_outlined, size: 48),
              const SizedBox(height: 12),
              Text(message, textAlign: TextAlign.center),
              const SizedBox(height: 16),
              OutlinedButton(onPressed: onRetry, child: const Text('Try again')),
            ],
          ),
        ),
      );
}
