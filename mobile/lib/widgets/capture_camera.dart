import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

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

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _setUpCamera();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    super.dispose();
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
      // camera, which is also the sharper of the two.
      final wanted = widget.modality == Modality.iris
          ? CameraLensDirection.front
          : CameraLensDirection.back;
      final camera = cameras.firstWhere(
        (c) => c.lensDirection == wanted,
        orElse: () => cameras.first,
      );

      final controller = CameraController(
        camera,
        ResolutionPreset.high,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.jpeg,
      );
      await controller.initialize();
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() {
        _controller = controller;
        _error = null;
      });
    } on CameraException catch (e) {
      setState(() => _error = e.description ?? 'Could not open the camera.');
    }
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
                : FilledButton.icon(
                    onPressed: _capture,
                    icon: const Icon(Icons.camera_alt),
                    label: Text(widget.actionLabel),
                    style: FilledButton.styleFrom(
                      padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 16),
                    ),
                  ),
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
