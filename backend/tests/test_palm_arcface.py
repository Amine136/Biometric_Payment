"""Tests for the real palmprint recognizer.

Skipped when torch/opencv or the model package are absent, so the suite still runs on a machine
that has not installed them.

Scope note, deliberately narrow: these check the **integration contract** -- output shape, unit
norm, that the ROI quality gates fire with the right machine-readable reason, and that a gallery
round-trips through enrolment and identification. They do *not* assert recognition accuracy. The
hands here are crude synthetic blobs; every one of them scores ~0.97 against every other, because
there is no real palm texture to tell them apart. Asserting discrimination on this data would be
measuring the generator, not the model. Accuracy is a property of the supplied checkpoint,
validated by whoever trained it (63 unseen identities, rank-1 99.7%) and re-checkable only with
real captures.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from app.config import settings

cv2 = pytest.importorskip("cv2", reason="opencv not installed")
pytest.importorskip("torch", reason="torch not installed")

from app.services.palm_arcface_recognizer import PalmArcFaceRecognizer  # noqa: E402
from app.services.recognition import CaptureRejected  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (settings.palm_package_dir / "palm_arcface.pt").exists(),
    reason="palm model package not vendored",
)

W, H = 720, 1280


def synth_palm(seed: int, *, wrist_off_edge: bool = True, bright_bg: bool = True) -> bytes:
    """A crude synthetic hand honouring (or breaking) the ROI preconditions.

    Bright background with a darker hand is the regime the ROI step assumes: its Otsu threshold is
    inverted, so it keeps what is *darker* than the background.
    """
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 245 if bright_bg else 35, np.uint8)
    skin = 110

    cx, cy = W // 2, int(H * 0.52)
    pw, ph = int(W * 0.30), int(H * 0.13)
    cv2.ellipse(img, (cx, cy), (pw, ph), 0, 0, 360, skin, -1)

    for i in range(4):
        ang = np.deg2rad(-90 + (i - 1.5) * (12 + rng.normal(0, 1.2)))
        length = int(H * (0.15 + 0.02 * np.sin(i + seed)))
        cv2.line(
            img,
            (int(cx + (i - 1.5) * pw * 0.45), cy - int(ph * 0.6)),
            (int(cx + length * np.cos(ang)), int(cy - ph * 0.7 + length * np.sin(ang))),
            skin,
            int(W * 0.055),
        )
    cv2.line(img, (cx - int(pw * 0.8), cy), (cx - int(pw * 1.5), cy - int(ph * 0.9)),
             skin, int(W * 0.06))

    # The forearm must leave the frame: that contact is how the ROI tells fingers from wrist.
    forearm_end = H + 50 if wrist_off_edge else int(H * 0.80)
    cv2.rectangle(img, (cx - int(pw * 0.52), cy + int(ph * 0.5)),
                  (cx + int(pw * 0.52), forearm_end), skin, -1)

    for k in range(3):
        cv2.line(img,
                 (cx - pw + int(rng.integers(0, 30)), cy - int(ph * 0.4) + k * int(ph * 0.35)),
                 (cx + pw - int(rng.integers(0, 30)), cy - int(ph * 0.1) + k * int(ph * 0.40)),
                 skin - 28, 3)
    img = cv2.GaussianBlur(img, (5, 5), 0)

    ok, buffer = cv2.imencode(".jpg", img)
    assert ok
    return buffer.tobytes()


def synth_dark_slab() -> bytes:
    """A dark rectangle running off the bottom edge -- a laptop keyboard, in effect.

    This is the failure the package's own gates cannot see. Otsu is inverted, so on a bright
    background it keeps whatever is *darker*; a keyboard, a dark table or a patterned rug therefore
    segments instead of the hand, with a plausible radius, plausible background fraction and proper
    border contact. Three real capture rounds were lost to exactly this before the shape gates
    existed -- see context.md section 12.
    """
    img = np.full((H, W), 245, np.uint8)
    cv2.rectangle(img, (int(W * 0.18), int(H * 0.34)), (int(W * 0.82), H + 40), 40, -1)
    ok, buffer = cv2.imencode(".jpg", img)
    assert ok
    return buffer.tobytes()


@pytest.fixture(scope="module")
def recognizer() -> PalmArcFaceRecognizer:
    return PalmArcFaceRecognizer(package_dir=settings.palm_package_dir, device="cpu")


@pytest.fixture(scope="module")
def gated() -> PalmArcFaceRecognizer:
    """The recognizer as app.services.recognition builds it: shape gates at configured strength."""
    return PalmArcFaceRecognizer(
        package_dir=settings.palm_package_dir,
        device="cpu",
        min_finger_valleys=settings.palm_min_finger_valleys,
        max_palm_pos=settings.palm_max_palm_pos,
    )


def test_package_declares_its_own_dimension_and_threshold(recognizer):
    """Dimension comes from the package, never from EMBEDDING_DIM, so the two cannot drift."""
    assert recognizer.dim == 512
    assert recognizer.dim != settings.embedding_dim
    assert recognizer.package_threshold == pytest.approx(0.372)
    assert "resnet18-arcface" in recognizer.model_version


def test_embedding_is_a_512d_unit_vector(recognizer):
    vector = recognizer.embed(synth_palm(1))

    assert vector.shape == (512,)
    assert vector.dtype == np.float32
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)


def test_model_stays_in_eval_mode(recognizer):
    """BatchNorm1d in train mode would normalise by batch statistics and corrupt every embedding.

    Also worth pinning because it is invisible: nothing would raise, scores would just degrade.
    """
    assert not recognizer._model.training

    first = recognizer.embed(synth_palm(1))
    second = recognizer.embed(synth_palm(1))
    # Deterministic for identical input -- which BatchNorm in train mode would not be.
    assert float(first @ second) == pytest.approx(1.0, abs=1e-6)


def test_floating_hand_is_rejected_with_no_border_anchor(recognizer):
    with pytest.raises(CaptureRejected) as excinfo:
        recognizer.embed(synth_palm(1, wrist_off_edge=False))

    assert excinfo.value.reason == "no_border_anchor"
    assert "edge" in excinfo.value.message.lower()


def test_dark_background_is_rejected(recognizer):
    """The ROI's Otsu step assumes a background brighter than the hand."""
    with pytest.raises(CaptureRejected) as excinfo:
        recognizer.embed(synth_palm(1, bright_bg=False))

    assert excinfo.value.reason in ("no_hand_detected", "too_much_background")


def test_palm_too_small_is_reported_when_the_gate_is_raised(recognizer):
    """rad_min is camera-geometry dependent, so it must be overridable and must report `radius`."""
    strict = PalmArcFaceRecognizer(
        package_dir=settings.palm_package_dir, device="cpu", rad_min_override=10_000.0
    )
    with pytest.raises(CaptureRejected) as excinfo:
        strict.embed(synth_palm(1))

    assert excinfo.value.reason == "palm_too_small"
    # The measured radius travels with the rejection; recalibration needs those numbers.
    assert excinfo.value.info["radius"] > 0


def test_unreadable_bytes_are_rejected_not_crashed(recognizer):
    with pytest.raises(CaptureRejected) as excinfo:
        recognizer.embed(b"this is not an image")

    assert excinfo.value.reason == "no_hand_detected"


def test_exif_orientation_is_applied(recognizer, tmp_path):
    """The adapter must keep cv2.imread semantics, which apply EXIF orientation.

    Not because the model would otherwise see a sideways hand -- roi.py normalises rotation on its
    own. Because roi.py rescales to SMALL_W=400 *wide* and measures the palm radius in that frame,
    so reading the same photo as 720x1280 or as 1280x720 gives materially different radii from the
    same hand, and `radius` is exactly what the palm_too_small gate compares against. Swapping the
    temp file for cv2.imdecode would silently decalibrate that gate on every phone capture.
    """
    from PIL import Image

    upright_bytes = synth_palm(1)

    # Rotate the pixels, then tag the file to rotate them back on read.
    raw = cv2.imdecode(np.frombuffer(upright_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    ok, buffer = cv2.imencode(".jpg", cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE))
    assert ok

    image = Image.open(io.BytesIO(buffer.tobytes()))
    exif = image.getexif()
    exif[274] = 8  # orientation 8 = rotate 90 CCW on read, undoing the rotation above
    tagged_path = tmp_path / "tagged.jpg"
    image.save(tagged_path, format="JPEG", exif=exif)
    untagged_path = tmp_path / "untagged.jpg"
    Image.open(io.BytesIO(buffer.tobytes())).save(untagged_path, format="JPEG")

    upright_path = tmp_path / "upright.jpg"
    upright_path.write_bytes(upright_bytes)

    def radius(path) -> float:
        result = recognizer._roi.palm_roi(str(path))
        assert result is not None
        return result[1]["radius"]

    upright_radius = radius(upright_path)
    tagged_radius = radius(tagged_path)
    untagged_radius = radius(untagged_path)

    # Honouring the tag reproduces the upright geometry; ignoring it does not.
    assert tagged_radius == pytest.approx(upright_radius, rel=0.02)
    assert abs(untagged_radius - upright_radius) > abs(tagged_radius - upright_radius)

    # And the path the recognizer actually takes is the one that honours it.
    assert recognizer.embed(tagged_path.read_bytes()) is not None


def test_dark_slab_passes_every_dimension_gate_but_fails_the_shape_gate(gated):
    """The whole point of the shape gates: a keyboard is not caught by radius or bg_frac.

    Pinned as two assertions on purpose. The first records *why* the gate had to exist -- if a
    future change makes the package's own gates catch this, that assertion fails and this test
    should be re-read rather than deleted.
    """
    ungated = PalmArcFaceRecognizer(package_dir=settings.palm_package_dir, device="cpu")
    assert ungated.embed(synth_dark_slab()) is not None, "expected the package gates to pass a slab"

    with pytest.raises(CaptureRejected) as excinfo:
        gated.embed(synth_dark_slab())

    assert excinfo.value.reason == "no_finger_structure"
    assert excinfo.value.info["valleys"] == 0


def test_shape_gates_accept_a_good_capture(gated):
    """A gate that rejects genuine captures costs sales. Every synthetic hand must survive it."""
    for seed in range(6):
        assert gated.embed(synth_palm(seed)) is not None


def test_forearm_crop_is_rejected_with_its_measured_position():
    """position is calibrated on one person's captures, so it must be tunable and must be reported.

    Driven by an unreachable threshold rather than a synthetic forearm: what is pinned here is the
    gate's plumbing -- that it fires, names itself, and carries the number needed to recalibrate it.
    """
    strict = PalmArcFaceRecognizer(
        package_dir=settings.palm_package_dir, device="cpu", max_palm_pos=-1.0
    )
    with pytest.raises(CaptureRejected) as excinfo:
        strict.embed(synth_palm(1))

    assert excinfo.value.reason == "forearm_not_palm"
    assert 0.0 <= excinfo.value.info["position"] <= 1.0


def test_rejection_info_is_json_serialisable(gated):
    """info travels inside an HTTPException detail. return_debug puts numpy arrays in it, and one
    leaking through would turn a clear CAPTURE_REJECTED into a 500 at the till."""
    import json

    with pytest.raises(CaptureRejected) as excinfo:
        gated.embed(synth_dark_slab())

    json.dumps(excinfo.value.info)


def test_diagnostics_and_the_gate_share_one_implementation():
    """palm_diagnostics prints the numbers the gates test. Two copies would drift and mislead."""
    import inspect

    from scripts import palm_diagnostics

    assert "palm_shape_metrics" in inspect.getsource(palm_diagnostics.circle_position)


def test_contrast_gate_catches_a_dark_object_a_hand_shape_would_not_trip():
    """The slab is dark *and* fingerless; a real keyboard can be either. Pin the contrast gate on
    its own, with the valley gate disabled, so it is tested rather than shadowed."""
    contrast_only = PalmArcFaceRecognizer(
        package_dir=settings.palm_package_dir,
        device="cpu",
        min_contrast_ratio=settings.palm_min_contrast_ratio,
    )
    with pytest.raises(CaptureRejected) as excinfo:
        contrast_only.embed(synth_dark_slab())

    assert excinfo.value.reason == "dark_object_detected"
    assert excinfo.value.info["contrast"] < settings.palm_min_contrast_ratio


def test_contrast_floor_leaves_headroom_for_darker_skin(gated):
    """The floor exists to catch furniture, not to decide what a hand looks like.

    Calibration skin was one person's. A darker palm on a bright background produces a lower ratio
    legitimately, so the floor must stay well under the observed skin range -- if someone tightens
    it toward the calibration data, this fails.
    """
    assert settings.palm_min_contrast_ratio <= 0.50, (
        "contrast floor tightened toward one person's skin tone; re-measure across several people "
        "before raising it"
    )
    assert gated.embed(synth_palm(1)) is not None
