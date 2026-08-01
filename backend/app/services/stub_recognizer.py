"""Placeholder recognizer used until the real .pth checkpoints are supplied.

It is deliberately *content-based*, not a hash of the image bytes. A hash avalanches: a fresh
camera capture of the same eye would produce a completely unrelated vector, so enrolment would
never match a later scan and the app could only be demoed by re-uploading byte-identical files.

Instead: grayscale -> small thumbnail -> flatten -> mean-centre -> L2-normalise. Similar captures
of the same subject land near each other, so the full flow (enrol -> scan -> identify -> charge)
is genuinely demoable before any ML dependency is installed.

Mean-centring matters. Raw pixel intensities are all positive, which would make *every* pair of
images score ~0.95 cosine similarity and no threshold could separate a match from a stranger.
Centring puts unrelated images near 0 and leaves real similarity visible.

This is a weak recognizer and is not meant to be otherwise. Its only job is to keep the system
buildable and testable end to end; accuracy arrives with the real models.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services.recognition import RecognitionError, l2_normalize


class StubRecognizer:
    def __init__(self, modality: str, dim: int) -> None:
        self.modality = modality
        self.dim = dim
        self.model_version = f"stub-thumbnail-v1-d{dim}"
        self._side = math.ceil(math.sqrt(dim))

    def embed(self, image_bytes: bytes) -> np.ndarray:
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image = ImageOps.exif_transpose(image)
            image = image.convert("L")
        except (UnidentifiedImageError, OSError) as exc:
            raise RecognitionError("Unreadable image file") from exc

        # Equalising first makes the vector far less sensitive to exposure differences between
        # the enrolment shot and the till scan.
        image = ImageOps.equalize(image)
        image = image.resize((self._side, self._side), Image.Resampling.BILINEAR)

        pixels = np.asarray(image, dtype=np.float32).reshape(-1)[: self.dim]
        if pixels.size < self.dim:
            pixels = np.pad(pixels, (0, self.dim - pixels.size))

        centred = pixels - pixels.mean()
        if not np.any(centred):
            raise RecognitionError("Image is uniform; no biometric signal to encode.")
        return l2_normalize(centred)
