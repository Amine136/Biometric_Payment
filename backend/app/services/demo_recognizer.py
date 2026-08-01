"""Fake recognizer for testing on a real phone, until the trained models arrive.

The thumbnail stub is content-based, which is fine for synthetic tests but falls apart against a
real camera: framing, distance and lighting move enough between the enrolment shot and the till
scan that the similarity drops under the threshold and every payment returns NO_MATCH.

This recognizer sidesteps recognition entirely. It keeps N fixed "identity slots" -- N random
high-dimensional vectors, which are mutually near-orthogonal (cosine ~0), so slots never collide
with one another -- and every captured image is snapped onto one of them, plus a little jitter so
the numbers look like a real match rather than a hard 1.0000.

Consequence: whoever enrolled into that slot is the person the till identifies. The biometrics are
pure theatre; everything downstream (FAISS search, threshold, margin rule, charge, history) is the
real code path, which is exactly what needs testing on the phone.

Two ways to choose the slot, set by DEMO_SELECTION:

  content (default)  the slot comes from the image's average brightness. Deterministic: point the
                     camera at a similar scene and you land on the same identity, so enrol-then-pay
                     reproduces reliably. This is the one to demo with.

  random             a uniformly random slot per scan, as if a stranger walked up. Realistic-feeling
                     but with a single enrolled user you get NO_MATCH about (N-1)/N of the time,
                     so it is better for exercising the failure paths than the happy one.

NEVER ship this. It is guarded by RECOGNIZER_BACKEND=demo and refuses to load unless asked for.
"""

from __future__ import annotations

import io
import logging
import random

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services.recognition import RecognitionError, l2_normalize

logger = logging.getLogger(__name__)

# Fixed seed: the slots must be identical across restarts, or enrolments made before a restart
# would no longer match scans made after it.
_SLOT_SEED = 20240517


class DemoRecognizer:
    def __init__(
        self,
        modality: str,
        dim: int,
        slots: int = 5,
        selection: str = "content",
        jitter: float = 0.01,
    ) -> None:
        self.modality = modality
        self.dim = dim
        self.slots = max(2, slots)
        self.selection = selection.lower()
        self.jitter = jitter
        self.model_version = f"demo-{self.selection}-{self.slots}slots-d{dim}"

        # Separate slot sets per modality, so an iris scan cannot match a palm enrolment.
        seed = _SLOT_SEED + (0 if modality == "iris" else 1)
        rng = np.random.default_rng(seed)
        self._slots = np.vstack(
            [l2_normalize(rng.standard_normal(dim)) for _ in range(self.slots)]
        )

        logger.warning(
            "%s is using the DEMO recognizer (%s). Biometrics are simulated: every scan is "
            "snapped onto one of %d fixed identities.",
            modality, self.model_version, self.slots,
        )

    def _slot_for(self, image_bytes: bytes) -> int:
        if self.selection == "random":
            return random.randrange(self.slots)

        # Average brightness, bucketed. Cheap, stable under small framing changes, and easy to
        # steer by hand: a dark scene and a bright scene are reliably different people.
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image = ImageOps.exif_transpose(image).convert("L")
        except (UnidentifiedImageError, OSError) as exc:
            raise RecognitionError("Unreadable image file") from exc

        image = image.resize((32, 32), Image.Resampling.BILINEAR)
        brightness = float(np.asarray(image, dtype=np.float32).mean())  # 0..255
        return min(int(brightness / 256 * self.slots), self.slots - 1)

    def embed(self, image_bytes: bytes) -> np.ndarray:
        if not image_bytes:
            raise RecognitionError("Empty image")

        slot = self._slot_for(image_bytes)
        vector = self._slots[slot].copy()

        if self.jitter > 0:
            # Enough wobble that the reported match reads like ~99% rather than a suspicious
            # 100%, but far too little to cross into a neighbouring slot.
            noise = np.random.default_rng().standard_normal(self.dim) * self.jitter
            vector = l2_normalize(vector + noise.astype(np.float32))

        logger.info("demo recognizer (%s): image mapped to identity slot %d", self.modality, slot)
        return vector
