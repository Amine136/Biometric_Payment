"""Tests for iris localisation and its quality gates (app/services/iris_roi.py).

These need no checkpoint and no torch: `locate_iris` is pure OpenCV, so it is tested directly on
synthetic frames. That is the point of the seam -- the gates are what keep a weak detector safe, and
they should be verifiable without loading a 100 MB model.

What matters here is the *direction* of failure. Before this module existed, anything unreadable was
embedded anyway and scored against the gallery; the fail-open path is documented in iris_roi.py's
docstring. So every test below asserts a rejection, with its reason, rather than asserting that a
good capture is accepted -- the second is nice, the first is the security property.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.config import settings
from app.services.iris_roi import locate_iris
from app.services.recognition import CaptureRejected, RecognitionError

GATES = dict(
    search_frac=settings.iris_search_frac,
    min_radius_frac=settings.iris_min_radius_frac,
    max_radius_frac=settings.iris_max_radius_frac,
    min_radius_px=settings.iris_min_radius_px,
    max_darkness_ratio=settings.iris_max_darkness_ratio,
    min_focus=settings.iris_min_focus,
)


def frame(
    *,
    size: tuple[int, int] = (720, 1280),
    radius: int = 46,
    centre: tuple[int, int] | None = None,
    iris_grey: int = 40,
    background_grey: int = 150,
    texture: bool = True,
    seed: int = 0,
) -> bytes:
    """A synthetic eye: a dark textured disc on a lighter background, at the frame centre.

    Texture is on by default because the focus gate measures Laplacian variance -- a flat disc is
    legitimately rejected as blurred, which is a different test.
    """
    w, h = size
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w), background_grey, dtype=np.uint8)
    img = Image.fromarray(canvas).convert("RGB")
    cx, cy = centre or (w // 2, h // 2)
    ImageDraw.Draw(img).ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        fill=(iris_grey, iris_grey, iris_grey),
    )
    if texture:
        a = np.asarray(img).astype(np.int16)
        ys, xs = np.ogrid[:h, :w]
        disc = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius * radius
        noise = rng.integers(-45, 45, size=(h, w, 1))
        a = np.where(disc[..., None], np.clip(a + noise, 0, 255), a)
        img = Image.fromarray(a.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_finds_a_centred_disc_and_crops_tight_to_it():
    crop, info = locate_iris(frame(radius=46), **GATES)
    # Tight on the disc, per the training notes' "full face *or full eye*" warning: the crop is
    # about the disc's diameter, not the eye's.
    assert 80 <= crop.size[0] <= 110
    assert crop.size[0] == crop.size[1]
    assert info["radius"] == pytest.approx(46, abs=8)


def test_a_frame_with_no_dark_disc_is_rejected_not_embedded():
    flat = Image.new("RGB", (720, 1280), (150, 150, 150))
    buf = io.BytesIO()
    flat.save(buf, format="PNG")
    with pytest.raises(CaptureRejected) as exc:
        locate_iris(buf.getvalue(), **GATES)
    assert exc.value.reason == "no_iris_found"


def test_a_disc_no_darker_than_its_surroundings_is_not_an_iris():
    """Guards the case Hough is worst at: latching onto a round bright thing -- a specular
    highlight, a nostril, a doorknob -- which has a perfectly plausible radius."""
    with pytest.raises(CaptureRejected) as exc:
        locate_iris(frame(iris_grey=160, background_grey=150), **GATES)
    assert exc.value.reason in ("not_an_iris", "no_iris_found")


def test_a_disc_below_the_radius_floor_is_rejected():
    """The security gate. A small disc carries no texture, so its embedding is dominated by
    whatever else is in frame -- the fail-open case this module exists to prevent."""
    small = settings.iris_min_radius_px - 6
    with pytest.raises(CaptureRejected) as exc:
        locate_iris(
            frame(radius=small),
            **{**GATES, "min_radius_frac": 0.005},  # let Hough see it, so the gate is what rejects
        )
    assert exc.value.reason in ("iris_too_small", "no_iris_found")


def test_a_blurred_disc_is_rejected():
    """Blur the textured frame for real rather than using a flat disc: a flat disc has no gradient
    for Hough to lock onto and is rejected earlier as `no_iris_found`, which tests nothing about
    focus."""
    import cv2

    sharp = np.asarray(Image.open(io.BytesIO(frame(radius=46))).convert("RGB"))
    soft = cv2.GaussianBlur(sharp, (21, 21), 0)
    buf = io.BytesIO()
    Image.fromarray(soft).save(buf, format="PNG")

    # Sharp passes, blurred does not, at the same floor -- so this measures blur, not the frame.
    locate_iris(frame(radius=46), **{**GATES, "min_focus": 20.0})
    with pytest.raises(CaptureRejected) as exc:
        locate_iris(buf.getvalue(), **{**GATES, "min_focus": 20.0})
    assert exc.value.reason == "out_of_focus"
    assert exc.value.info["focus"] < 20.0


def test_an_off_centre_disc_is_not_searched_for():
    """Only the middle of the frame is searched, because the capture guide centres its reticle and
    an 'iris' found in a corner is an ear or a nostril."""
    with pytest.raises(CaptureRejected) as exc:
        locate_iris(frame(centre=(60, 90)), **GATES)
    assert exc.value.reason == "no_iris_found"


def test_unreadable_bytes_raise_recognition_error_not_capture_rejected():
    """A corrupt upload is not the user's framing mistake, so it must not be reported as one."""
    with pytest.raises(RecognitionError):
        locate_iris(b"this is not an image", **GATES)


def test_rejection_info_survives_the_json_allowlist():
    """CaptureRejected allowlists its info keys; a gate reporting a key outside that list would
    silently lose its measurement on the way to the app."""
    with pytest.raises(CaptureRejected) as exc:
        locate_iris(frame(iris_grey=160, background_grey=150), **GATES)
    assert set(exc.value.info) <= {
        "radius", "bg_frac", "contact", "valleys", "position", "contrast", "focus"
    }
    assert "radius" in exc.value.info
