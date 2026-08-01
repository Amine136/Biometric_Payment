"""Real palmprint recognizer -- ResNet-18 + ArcFace, with the supplied ROI preprocessing.

This is a *separate* file from torch_recognizer.py on purpose. That scaffold was written for a
ResNet50 + PIL + plain-resize iris model and shares nothing with this pipeline: ResNet-18 trunk,
OpenCV ROI extraction, CLAHE, grayscale replicated to three channels. Retrofitting one onto the
other would obscure both.

The vendored package (`backend/models/palm_arcface/`) holds roi.py, config.json and the .pth, and
is used **as supplied**. roi.py in particular must not be edited: its preprocessing has to match
training byte-for-byte or every embedding is meaningless.

What this class adds is only the adapter to this project's seam:
  * `embed(image_bytes) -> np.float32[512]`, L2-normalised, so FAISS IndexFlatIP gives cosine
  * the package's quality gates surfaced as `CaptureRejected` with a machine-readable reason,
    instead of a silent bad embedding

Note the ArcFace head in the checkpoint ('head') is a training-time construct that shapes the
embedding space via the margin loss. Inference needs only the trunk's embedding, so 'head' and
'tr_classes' are ignored, exactly as the integration spec says.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from app.services.recognition import CaptureRejected, RecognitionError, l2_normalize

logger = logging.getLogger(__name__)

# A convexity defect counts as a finger valley when it is deeper than this fraction of sqrt(area),
# which keeps the count scale-invariant as the hand's apparent size changes.
FINGER_VALLEY_DEPTH = 0.06


def palm_shape_metrics(roi, small_gray) -> dict | None:
    """Shape measurements of the segmented blob, for the "is this actually a hand?" gates.

    The package's own gates measure the ROI's *dimensions* -- radius, background fraction, whether
    the shape touches a frame edge. All of them pass when the segmentation latched onto the wrong
    object entirely, because a keyboard has a perfectly plausible radius. These measure the shape:

      valleys   deep convexity defects, i.e. the gaps between spread fingers. A hand has 3-5. A
                keyboard, a rug or a sheet of paper has 0-2.
      position  where the inscribed circle landed along the hand span, 0.0 = fingertips,
                1.0 = wrist end. A palm centre sits at 0.42-0.65; higher means roi.py found the
                forearm and the "palm" crop is really a wrist crease.
      contrast  mean brightness of the selected shape over mean brightness of everything else.
                Skin on a bright background sits at 0.66-0.82; a keyboard sits at 0.20-0.26. This
                is a ratio rather than an absolute level so that it responds to "the segmentation
                grabbed something much darker than a hand would be" rather than to how dark the
                hand itself is -- see the fairness note on the threshold in config.py.

    Takes the already-resized SMALL_W-wide frame so this cannot disagree with what palm_roi() saw.
    Mirrors palm_roi()'s own rotation sequence rather than reimplementing it, so `position` is
    measured in the same frame the recognizer used. `scripts/palm_diagnostics.py` reports these same
    numbers by calling this function -- the gate and the diagnostic must never drift apart.
    """
    import cv2

    mask, contour = roi.hand_mask(small_gray)
    if mask is None:
        return None
    anchor, _ = roi.wrist_anchor(mask)

    selected = mask > 0
    rest = ~selected
    contrast = (
        float(small_gray[selected].mean()) / max(float(small_gray[rest].mean()), 1e-6)
        if rest.any()
        else 1.0
    )

    area = max(cv2.contourArea(contour), 1.0)
    valleys = 0
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    if hull_idx is not None and len(hull_idx) > 3:
        defects = cv2.convexityDefects(contour, hull_idx)
        if defects is not None:
            floor = FINGER_VALLEY_DEPTH * math.sqrt(area)
            valleys = sum(1 for d in defects if d.flatten()[3] / 256.0 > floor)

    box = cv2.boxPoints(cv2.minAreaRect(contour))
    e0, e1 = box[1] - box[0], box[2] - box[1]
    major = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    phi = math.degrees(math.atan2(major[1], major[0])) - 90.0

    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] == 0:
        return None
    centre = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])

    rotated, matrix = roi._rotate_expand(mask, centre, phi)
    rows = np.flatnonzero((rotated > 0).any(axis=1))
    if rows.size == 0:
        return None
    if anchor is not None:
        moved = matrix @ np.array([anchor[0], anchor[1], 1.0])
        if not moved[1] > 0.5 * (rows[0] + rows[-1]):
            rotated, _ = roi._rotate_expand(mask, centre, phi + 180.0)
            rows = np.flatnonzero((rotated > 0).any(axis=1))
            if rows.size == 0:
                return None

    geometry = roi.palm_center_dt(rotated, True)
    if geometry is None:
        return None
    row, _, radius = geometry
    top, bottom = int(rows[0]), int(rows[-1])
    span = max(bottom - top, 1)
    cols = np.flatnonzero((rotated > 0).any(axis=0))
    width = max(int(cols[-1] - cols[0]), 1) if cols.size else 1
    return {
        "valleys": int(valleys),
        "position": float((row - top) / span),
        "contrast": contrast,
        "radius": float(radius),
        "aspect": float(span / width),
    }


class PalmArcFaceRecognizer:
    modality = "palm"

    def __init__(
        self,
        package_dir: Path,
        device: str = "cpu",
        rad_min_override: float | None = None,
        min_finger_valleys: int = 0,
        max_palm_pos: float = 1.0,
        min_contrast_ratio: float = 0.0,
    ) -> None:
        import torch
        import torch.nn as nn
        from torchvision.models import resnet18

        package_dir = Path(package_dir)
        config_path = package_dir / "config.json"
        checkpoint_path = package_dir / "palm_arcface.pt"
        roi_path = package_dir / "roi.py"

        for required in (config_path, checkpoint_path, roi_path):
            if not required.exists():
                raise FileNotFoundError(
                    f"Palm model package incomplete: missing {required}. The package must contain "
                    f"roi.py, config.json and palm_arcface.pt together, or keep "
                    f"PALM_RECOGNIZER_BACKEND=stub."
                )

        self.cfg = json.loads(config_path.read_text())
        self.dim = int(self.cfg["emb_dim"])
        self.gallery_k = int(self.cfg.get("gallery_k", 5))
        self.package_threshold = float(self.cfg["threshold"])
        self.max_bg_frac = float(self.cfg["max_bg_frac"])
        # The shipped rad_min is calibrated to one camera geometry. Overridable, but the default is
        # the package's own value -- see the recalibration note in context.md.
        self.rad_min = float(rad_min_override if rad_min_override else self.cfg["rad_min"])
        # Shape gates. The defaults here are permissive (0 valleys, position anywhere) so that
        # constructing the recognizer directly -- as the tests do -- exercises the package's own
        # gates only. app.services.recognition passes the configured values.
        self.min_finger_valleys = int(min_finger_valleys)
        self.max_palm_pos = float(max_palm_pos)
        self.min_contrast_ratio = float(min_contrast_ratio)
        self.model_version = f"palm-resnet18-arcface-d{self.dim}:{checkpoint_path.name}"

        self._torch = torch
        self._device = torch.device(device)
        self._roi = self._load_roi_module(roi_path)

        # Trunk exactly as trained: resnet18 minus its classifier, then Linear(512,dim)+BatchNorm1d.
        # Module names must match the checkpoint's keys.
        class Net(nn.Module):
            def __init__(self, emb: int) -> None:
                super().__init__()
                bb = resnet18(weights=None)
                self.backbone = nn.Sequential(*list(bb.children())[:-1])
                self.neck = nn.Sequential(nn.Flatten(), nn.Linear(512, emb), nn.BatchNorm1d(emb))

            def forward(self, x):
                return self.neck(self.backbone(x))

        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        if "net" not in checkpoint:
            raise RecognitionError(
                f"Palm checkpoint has keys {sorted(checkpoint)!r}; expected a 'net' entry."
            )
        model = Net(self.dim)
        model.load_state_dict(checkpoint["net"])

        # eval() is mandatory, not cosmetic: the neck ends in BatchNorm1d, which in train mode
        # would normalise using the batch's own statistics and silently corrupt every embedding.
        self._model = model.to(self._device).eval()

        self._mean = torch.tensor(self.cfg["mean"]).view(3, 1, 1)
        self._std = torch.tensor(self.cfg["std"]).view(3, 1, 1)

    @staticmethod
    def _load_roi_module(roi_path: Path):
        """Import the vendored roi.py by path, without putting the package dir on sys.path."""
        import importlib.util

        spec = importlib.util.spec_from_file_location("palm_roi_vendored", roi_path)
        if spec is None or spec.loader is None:
            raise RecognitionError(f"Could not load ROI module from {roi_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def embed(self, image_bytes: bytes) -> np.ndarray:
        crop = self._extract_roi(image_bytes)

        # Grayscale 224x224 -> 3 identical channels -> ImageNet normalisation, as trained.
        torch = self._torch
        x = torch.from_numpy(crop).unsqueeze(0).repeat(3, 1, 1).float().div_(255)
        x = ((x - self._mean) / self._std).unsqueeze(0).to(self._device)
        with torch.no_grad():
            out = self._model(x)

        vector = out.squeeze(0).cpu().numpy()
        if vector.size != self.dim:
            raise RecognitionError(
                f"Palm model produced dim {vector.size} but the package declares {self.dim}"
            )
        return l2_normalize(vector)

    def _extract_roi(self, image_bytes: bytes) -> np.ndarray:
        """Run the vendored ROI extraction and apply its quality gates.

        roi.palm_roi() takes a *path* and reads it with cv2.imread. We therefore write the upload
        to a temp file rather than using cv2.imdecode on the bytes.

        This is deliberate and must not be "optimised" away: cv2.imread applies EXIF orientation,
        cv2.imdecode does not, and phone captures from the Flutter app carry orientation tags. One
        of the existing captures is stored 640x360 with orientation=6 and only becomes an upright
        360x640 hand once imread applies it.

        The consequence is *not* that the model would see a sideways hand -- roi.py normalises
        rotation itself, aligning the minAreaRect major axis and using the wrist anchor to decide
        which end is which. It is that the frame's width changes. roi.py rescales every image to
        SMALL_W=400 wide and measures the palm radius in that frame, so a 640-wide read and a
        360-wide read of the same photo yield different radii from the same hand -- and `radius` is
        what the palm_too_small gate tests. Training used imread; imread is therefore the only
        faithful path, and the gate is only calibrated against it.
        """
        suffix = ".jpg"
        fd, temp_path = tempfile.mkstemp(suffix=suffix, prefix="palm-roi-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(image_bytes)

            # return_debug only adds keys to `info` -- the crop is byte-identical either way. We
            # want info["small"], the SMALL_W-wide frame palm_roi() actually segmented, so the
            # shape gates measure exactly what the model was about to be fed.
            result = self._roi.palm_roi(temp_path, return_debug=True)
            if result is None:
                raise CaptureRejected(
                    "no_hand_detected",
                    "No hand found in the image. Use a plain, bright background.",
                )
            crop, info = result
            # return_debug adds numpy arrays (`small`, `corners`, `circle`) to info. Those cannot
            # go into an HTTPException detail, which is JSON, so every gate reports this instead.
            reported = {
                k: v for k, v in info.items() if k not in ("small", "corners", "circle", "scale")
            }

            if not info["oriented"]:
                raise CaptureRejected(
                    "no_border_anchor",
                    "The hand must touch the edge of the frame. Let the wrist and forearm "
                    "run off the bottom edge.",
                    reported,
                )
            if info["radius"] < self.rad_min:
                raise CaptureRejected(
                    "palm_too_small",
                    "The palm is too small in the frame. Move the hand closer to the camera.",
                    reported,
                )
            if info["bg_frac"] > self.max_bg_frac:
                raise CaptureRejected(
                    "too_much_background",
                    "Too much background in the crop. Fill the frame with the open palm.",
                    reported,
                )

            # Everything above measures the ROI's dimensions, and a crop of a keyboard or a rug
            # satisfies all of it. These two ask whether the shape is a hand at all.
            shape = palm_shape_metrics(self._roi, info["small"])
            if shape is not None:
                reported.update(
                    valleys=shape["valleys"],
                    position=round(shape["position"], 3),
                    contrast=round(shape["contrast"], 3),
                )
                if shape["contrast"] < self.min_contrast_ratio:
                    raise CaptureRejected(
                        "dark_object_detected",
                        "The shape that was found is far darker than a hand on a bright "
                        "background -- the scanner has locked onto an object, not your palm. "
                        "Remove anything dark from the picture.",
                        reported,
                    )
                if shape["valleys"] < self.min_finger_valleys:
                    raise CaptureRejected(
                        "no_finger_structure",
                        "No fingers found in the shape that was detected -- the scanner has "
                        "most likely locked onto a dark object rather than the hand. Spread the "
                        "fingers and use a plain bright background with nothing else in frame.",
                        reported,
                    )
                if shape["position"] > self.max_palm_pos:
                    raise CaptureRejected(
                        "forearm_not_palm",
                        "The crop landed on the wrist, not the palm. Show less forearm -- only a "
                        "short stub of wrist crossing the bottom edge.",
                        reported,
                    )

            logger.info(
                "palm ROI ok: radius=%.1f bg_frac=%.3f contact=%.3f valleys=%s position=%s "
                "contrast=%s",
                info["radius"], info["bg_frac"], info["contact"],
                reported.get("valleys"), reported.get("position"), reported.get("contrast"),
            )
            return crop
        finally:
            Path(temp_path).unlink(missing_ok=True)
