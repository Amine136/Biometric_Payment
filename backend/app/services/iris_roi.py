"""Iris localisation and quality gates -- the step whose absence made the torch backend fail open.

Without this, `TorchRecognizer` resized the whole 720x1280 selfie to 224x224 and embedded it, and
the iris disc was about 1% of those pixels. Ablation on two stored captures: blacking out the iris
disc moved a genuine similarity from 0.6564 to 0.6573 (*up*), and blacking out the whole eye still
gave 0.6061 against the 0.60 threshold. The model was matching face and room. That is worse than the
"random noise" the training notes predict for uncropped input, because noise scores near zero and
fails closed, while scene matching clears threshold and fails open.

So this module is not an optimisation. Until it runs, there is no iris recognition happening.

## Why Hough circles and not a face-mesh landmarker

MediaPipe 1.0 removed the `solutions` API (`face_mesh` is gone); its Tasks replacement needs a
downloaded `.task` asset and pulls numpy 2.5, against this project's 2.2. OpenCV is already a
dependency, and the app's capture guide draws a centred reticle that coaches the eye into the middle
of the frame -- both stored captures put the iris within 25 px of frame centre. That makes a
centre-constrained Hough search a reasonable first cut.

It is a first cut. `locate_iris` is the seam: swap the detector inside it and the gates, the
recognizer and the calibration scripts are untouched.

## The gates are what make a weak detector safe

A missed detection must reject, never fall back to the full frame -- that is exactly the fail-open
behaviour above. Every gate raises `CaptureRejected` with a machine-readable reason the app already
knows how to display.

CALIBRATION WARNING: the numbers in config.py come from **two captures of one eye in one session**.
config.py already records what happened when the palm gates were tuned on the captures that happened
to be kept -- a wave of false rejects, because real captures cluster on the boundary. These floors
are therefore set well below what this sample showed, and they need re-measuring against the
multi-person dataset that IRIS_PLAN.md step 1 calls for.
"""

from __future__ import annotations

import io
import logging

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services.recognition import CaptureRejected, RecognitionError

logger = logging.getLogger(__name__)

# The annulus just outside the iris -- sclera and lid -- that "is this actually dark?" compares
# against. Starts past the limbus so a slightly loose radius does not sample the iris itself.
_RING_INNER = 1.35
_RING_OUTER = 2.00

# Every gate threshold in config.py was measured on 720-wide frames, and none of them are
# resolution-invariant: `param1`/`param2` inside HoughCircles are absolute Canny and accumulator
# thresholds, `min_radius_px` is absolute, and Laplacian variance rises with resolution because a
# bigger image resolves more edges. Raising the capture preset would therefore silently change what
# every one of them means -- measured on 2026-08-01, an image scaled past ~1620 wide stopped being
# detected at all (`no_iris_found`), because Hough's votes disperse as the radius grows.
#
# So detection and gating always happen at this width, which is what they were calibrated on, and
# only the final crop is taken from the full-resolution frame. Capture resolution then buys exactly
# what it should -- more pixels across the iris handed to the model -- and changes nothing about
# which captures are accepted. Frames at or below this width are untouched.
_WORK_WIDTH = 720

# Ceiling on decoded frame width. A compliant capture puts the iris at ~0.154 of frame width, so
# 3200 gives a ~490 px iris crop -- still more than double the 224 px the model resizes to, and
# comfortably past ISO/IEC 19794-6's 200 px recommendation. Above this, extra sensor pixels are
# discarded by that resize anyway, while decode time and memory keep growing: measured 2026-08-01,
# locate_iris cost 359 ms at 2160 px wide and 1069 ms at 4000 px.
_MAX_DECODE_WIDTH = 3200


def _decode(image_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        # Cap the decode. A main-camera sensor at ResolutionPreset.max can hand us 8000 px frames,
        # which cost seconds and hundreds of MB to decode -- for pixels nothing downstream can use,
        # since the crop is resized to 224x224 before the model ever sees it. `draft()` makes
        # libjpeg decode at a reduced scale directly, so this is nearly free rather than a resize
        # after the fact. _MAX_DECODE_WIDTH still leaves the crop several times oversampled.
        # Keyed on the SHORT side, because every fraction in this module is a fraction of the
        # frame's width and a phone capture is portrait -- so the short side is what becomes the
        # width after exif_transpose below. Capping on the long side instead would needlessly
        # resample an ordinary 2448x3264 frame (measured: 404 ms -> 917 ms for no benefit).
        if min(image.size) > _MAX_DECODE_WIDTH:
            # draft() only steps in powers of two and never undershoots, so on its own it leaves
            # anything up to 2x the cap. It is still worth calling first -- it makes the decode
            # itself cheap -- and the resize then enforces the cap exactly.
            image.draft(image.mode, (_MAX_DECODE_WIDTH, _MAX_DECODE_WIDTH))
            if min(image.size) > _MAX_DECODE_WIDTH:
                factor = _MAX_DECODE_WIDTH / min(image.size)
                image = image.resize(
                    (max(1, round(image.width * factor)), max(1, round(image.height * factor))),
                    Image.LANCZOS,
                )
        # Phone captures carry an EXIF rotation. Without this the search box is in the wrong place
        # on a portrait shot, and the crop lands on a cheek.
        return ImageOps.exif_transpose(image)
    except Image.DecompressionBombError as exc:
        # PIL refuses absurdly large images outright, before draft() gets a chance to shrink them.
        # Without this the endpoint 500s on an upload it should simply decline.
        raise RecognitionError("Image is too large to process") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise RecognitionError("Unreadable image file") from exc


def _score_circle(gray: np.ndarray, cx: int, cy: int, r: int) -> tuple[float, float]:
    """Return (mean inside the disc, mean in the surrounding annulus)."""
    h, w = gray.shape
    ys, xs = np.ogrid[:h, :w]
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    inside = gray[d2 <= r * r]
    ring = gray[(d2 > (_RING_INNER * r) ** 2) & (d2 <= (_RING_OUTER * r) ** 2)]
    if inside.size == 0 or ring.size == 0:
        return 0.0, 1.0
    return float(inside.mean()), float(ring.mean())


def locate_iris(
    image_bytes: bytes,
    *,
    search_frac: float,
    min_radius_frac: float,
    max_radius_frac: float,
    min_radius_px: int,
    max_darkness_ratio: float,
    min_focus: float,
    pad: float = 1.05,
    work_width: int = _WORK_WIDTH,
) -> tuple[Image.Image, dict]:
    """Find the iris disc and return it cropped, or raise CaptureRejected saying why not.

    The crop is square, centred on the disc, `pad` times its radius -- tight on the iris as the
    training notes require ("if you feed a full face **or full eye**, the model will output random
    noise"), with just enough margin that a slightly small radius estimate does not clip the limbus.

    Detection and every gate run on a copy scaled to `work_width`; only the final crop is taken from
    the full-resolution frame. See `_WORK_WIDTH` for why.
    """
    image = _decode(image_bytes)

    # Detect at a fixed working width, crop at full resolution. `scale` maps back.
    full_w = image.size[0]
    scale = 1.0
    if full_w > work_width:
        scale = full_w / work_width
        work = image.resize(
            (work_width, max(1, round(image.size[1] / scale))), Image.LANCZOS
        )
    else:
        work = image

    gray_full = np.asarray(work.convert("L"), dtype=np.uint8)
    h, w = gray_full.shape

    # Search only the middle of the frame. The capture guide centres its reticle, so an iris found
    # near a corner is a false positive -- a nostril, an ear, a doorknob.
    half = int(search_frac * w)
    cx0, cy0 = w // 2, h // 2
    x0, y0 = max(0, cx0 - half), max(0, cy0 - half)
    x1, y1 = min(w, cx0 + half), min(h, cy0 + half)
    roi = gray_full[y0:y1, x0:x1]

    min_r = max(1, int(min_radius_frac * w))
    max_r = max(min_r + 1, int(max_radius_frac * w))

    circles = cv2.HoughCircles(
        cv2.medianBlur(roi, 5),
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=max_r,
        param1=80,
        param2=25,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        raise CaptureRejected(
            "no_iris_found",
            "No eye was found in the middle of the frame. Line one eye up inside the circle and "
            "fill it, then hold still.",
            {"radius": 0.0},
        )

    # Hough ranks by accumulator strength, which favours whatever is roundest -- a specular
    # highlight or a nostril can outrank the iris. The iris is the *dark* disc, so re-rank the
    # candidates by how much darker they are than their surroundings and take the best.
    ranked = []
    for cx, cy, r in np.round(circles[0]).astype(int):
        inside, ring = _score_circle(roi, cx, cy, r)
        ranked.append((inside / ring if ring else 1.0, cx, cy, r, inside, ring))
    ranked.sort(key=lambda t: t[0])
    darkness, cx, cy, r, inside, ring = ranked[0]

    cx_full, cy_full = cx + x0, cy + y0
    # `radius` stays in working-image space, because every gate threshold is calibrated there.
    # `diameter_px` is the real thing -- iris pixels in the frame as captured -- and it is what
    # ISO/IEC 19794-6's 100 px floor and 200 px recommendation actually refer to. Reporting only the
    # working-space radius understates a high-resolution capture by exactly `scale`.
    info = {
        "radius": float(r),
        "contrast": round(darkness, 3),
        "diameter_px": round(2 * r * scale),
    }

    # --- gates ---------------------------------------------------------------
    if darkness > max_darkness_ratio:
        raise CaptureRejected(
            "not_an_iris",
            "That did not look like an eye. Line one eye up inside the circle, with the coloured "
            "part of the eye filling it.",
            info,
        )

    if r < min_radius_px:
        # The security gate. A small disc carries no texture, and the embedding of a texture-free
        # disc is dominated by whatever else is in frame -- which is the fail-open case this module
        # exists to prevent.
        raise CaptureRejected(
            "iris_too_small",
            "Move the camera closer. The eye needs to fill the circle for the pattern to be "
            "readable.",
            info,
        )

    box = int(r * pad)
    left, top = cx_full - box, cy_full - box
    if left < 0 or top < 0 or cx_full + box > w or cy_full + box > h:
        raise CaptureRejected(
            "iris_clipped",
            "The eye is too close to the edge of the frame. Centre it in the circle.",
            info,
        )

    # Focus is judged on the working-resolution crop, deliberately. Laplacian variance is not
    # comparable across resolutions, and `min_focus` was measured at this width; scoring the
    # full-res crop instead would quietly relax the gate on a higher-resolution capture.
    crop_gray = gray_full[top: cy_full + box, left: cx_full + box]
    focus = float(cv2.Laplacian(crop_gray.astype(np.float64), cv2.CV_64F).var())
    info["focus"] = round(focus, 1)
    if focus < min_focus:
        raise CaptureRejected(
            "out_of_focus",
            "The eye is blurred. Hold the phone steady, a little further away, and let it focus "
            "before capturing.",
            info,
        )

    # Map the working-resolution box back onto the original frame, so the model receives every
    # pixel the sensor captured across the iris rather than a 720-wide rescale of it.
    crop_box = (left, top, cx_full + box, cy_full + box)
    if scale != 1.0:
        crop_box = tuple(int(round(v * scale)) for v in crop_box)
        info["crop_px"] = crop_box[2] - crop_box[0]
        info["source_width"] = full_w

    logger.info(
        "iris roi: centre=(%d,%d) radius=%d darkness=%.3f focus=%.1f scale=%.2f crop=%dpx",
        cx_full, cy_full, r, darkness, focus, scale, crop_box[2] - crop_box[0],
    )
    return image.crop(crop_box), info
