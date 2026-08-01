"""THE SEAM.

Every route and service in this project talks to `Recognizer` and nothing else. It depends on no
ML library. The real palmprint model plugs in here as `palm_arcface_recognizer.py`, selected with
`PALM_RECOGNIZER_BACKEND=palm_arcface`, and no route or Flutter file needed rewriting to accept it.

Contract: `embed(image_bytes) -> np.float32[dim]`, L2-normalised so that a plain inner product is
the cosine similarity. FAISS indexes are built as IndexFlatIP on that assumption.

The backend is chosen **per modality**. Both now run real models at dim 512 -- palm a ResNet-18 +
ArcFace with vendored ROI extraction, iris a ResNet50 + ArcFace trained on CASIA -- but they arrived
separately and are calibrated separately, which a single global flag could not express.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from app.config import settings


class RecognitionError(RuntimeError):
    """Raised when an image cannot be turned into an embedding (unreadable, wrong format...)."""


class CaptureRejected(RecognitionError):
    """The image was readable but failed a quality gate before any embedding was produced.

    Distinct from a plain RecognitionError because it is the user's to fix: it carries a stable
    machine-readable `reason` so the app can show specific retry guidance ("let your wrist run off
    the bottom edge") instead of a generic failure. Rejecting here is the desirable behaviour --
    the alternative is a confident embedding of whatever the segmentation latched onto.
    """

    def __init__(self, reason: str, message: str, info: dict | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        # Measured geometry when the gate produced any: the palm package's own (radius, bg_frac,
        # contact) plus the shape measurements (valleys, position), and `focus` from the iris ROI's
        # blur gate. Logged and returned so capture geometry can be recalibrated against a real
        # camera. Allowlisted rather than passed through, because roi.py's debug info also carries
        # numpy arrays and this ends up as JSON.
        self.info = {
            k: v
            for k, v in (info or {}).items()
            if k in ("radius", "bg_frac", "contact", "valleys", "position", "contrast", "focus")
        }


@runtime_checkable
class Recognizer(Protocol):
    modality: str
    dim: int
    model_version: str

    def embed(self, image_bytes: bytes) -> np.ndarray:
        """Return an L2-normalised float32 vector of shape (dim,)."""
        ...


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise RecognitionError("Embedding has zero norm; the image carries no usable signal.")
    return (vector / norm).astype(np.float32)


_registry: dict[str, Recognizer] = {}


def _build(modality: str) -> Recognizer:
    backend = settings.backend_for(modality)
    if backend == "palm_arcface":
        if modality != "palm":
            raise ValueError(
                "palm_arcface is a palmprint model; it cannot back the "
                f"{modality!r} modality. Left and right palms are separate identities, but iris "
                f"is a different biometric entirely."
            )
        from app.services.palm_arcface_recognizer import PalmArcFaceRecognizer

        return PalmArcFaceRecognizer(
            package_dir=settings.palm_package_dir,
            device=settings.torch_device,
            rad_min_override=settings.palm_rad_min or None,
            min_finger_valleys=settings.palm_min_finger_valleys,
            max_palm_pos=settings.palm_max_palm_pos,
            min_contrast_ratio=settings.palm_min_contrast_ratio,
        )
    if backend == "stub":
        from app.services.stub_recognizer import StubRecognizer

        return StubRecognizer(modality=modality, dim=settings.embedding_dim)
    if backend == "demo":
        from app.services.demo_recognizer import DemoRecognizer

        return DemoRecognizer(
            modality=modality,
            dim=settings.embedding_dim,
            slots=settings.demo_slots,
            selection=settings.demo_selection,
        )
    if backend == "torch":
        from app.services.torch_recognizer import TorchRecognizer

        # No dim is passed: the checkpoint's own embedding layer is authoritative, exactly as the
        # palm model's dimension comes from its config.json. settings.embedding_dim governs only
        # the stub and demo backends, and reading it here would cap a 512-d model at 256.
        roi = None
        if modality == "iris" and settings.iris_roi_enabled:
            roi = {
                "search_frac": settings.iris_search_frac,
                "min_radius_frac": settings.iris_min_radius_frac,
                "max_radius_frac": settings.iris_max_radius_frac,
                "min_radius_px": settings.iris_min_radius_px,
                "max_darkness_ratio": settings.iris_max_darkness_ratio,
                "min_focus": settings.iris_min_focus,
            }
        return TorchRecognizer(
            modality=modality,
            checkpoint=settings.model_path(modality),
            device=settings.torch_device,
            roi=roi,
        )
    raise ValueError(f"Unknown recognizer backend {backend!r} for modality {modality!r}")


def get_recognizer(modality: str) -> Recognizer:
    """Recognizers are loaded once and cached; a torch checkpoint must not be re-read per request."""
    if modality not in _registry:
        _registry[modality] = _build(modality)
    return _registry[modality]


def reset_recognizers() -> None:
    """Drop cached recognizers (used by tests and after a backend switch)."""
    _registry.clear()
