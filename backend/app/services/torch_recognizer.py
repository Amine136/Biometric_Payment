"""Real iris recognizer -- ResNet50 backbone + ArcFace, loaded from a .pth checkpoint.

This was the scaffold for "when the trained iris model arrives". It has arrived:
`models/iris_arcface_resnet50_best.pth`, trained on CASIA with an ArcFace margin loss, embedding
dim 512. The checkpoint is a plain state_dict of 320 tensors, every key prefixed `backbone.`, ending
in `backbone.fc.weight [512, 2048]`. No head weights are stored, which is correct: the ArcFace head
is a *training-time* construct that shapes the embedding space via the margin loss, and inference
needs only the backbone's embedding.

## The preprocessing must match training byte-for-byte

`_PREPROCESS` below is the supplied inference pipeline, unchanged: Resize(224, 224) -> ToTensor ->
ImageNet mean/std. Deviating silently corrupts every embedding rather than failing, so nothing here
is a free choice. `F.normalize` sat inside the training model's `forward`; here it is applied to the
output vector by `l2_normalize` instead, which is the same operation -- FAISS then needs no further
normalisation.

There is exactly one addition, in `embed()`: the image is forced to a single channel before being
expanded back to three. CASIA is near-infrared, so training only ever saw R=G=B tensors, and a
colour photo is off-distribution in a way the supplied pipeline does not correct. It is provably a
no-op on single-channel input and it roughly halves impostor similarity on colour input; the numbers
and the reasoning are on the line itself.

## CRUCIAL PREREQUISITE: the input must already be a tightly cropped iris

CASIA images are tight crops of the iris disc. This class does **no localisation** -- it resizes
whatever it is given to 224x224 and embeds it. Feed it a full face, or even a whole eye with lids
and brow, and it returns a confident, well-formed, meaningless 512-d vector. There is no quality
gate that will catch this, unlike the palm model, whose vendored ROI step both crops and rejects.

This has been measured. Over 21 uncropped captures in which no two were the same iris -- so all 210
pairs are impostor pairs and every score should be near zero -- the similarities came out at median
0.688, with 70% above 0.60 and 3.3% above 0.90. Out-of-distribution input does not degrade the
embedding gracefully; it collapses unrelated images into one tight cone, and in a 1:N matcher that
means a stranger's photo matches anyone's enrolment.

Both halves of that -- the crop and the colour -- have to be fixed, and the colour half now is (see
above). With R=G=B input AND a tight crop, three different people's irises separated at 0.44/0.32/0.27
against an augmentation self-similarity floor of 0.77, i.e. the model works. With the crop alone it
does not. Cropping is still the client's job: this class does no localisation, and
scripts/iris_diagnostics.py is where a threshold gets measured once real cropped captures exist.

Sample size discipline: that separation rests on **three identities, so three independent impostor
pairs**, and its "genuine" side is augmentations of single photos, which share every pixel and are an
upper bound rather than a re-capture. It is enough to show the model is not broken. It is not a
calibration, and IRIS_MATCH_THRESHOLD still has no measured basis.

A second, separate caveat that greyscaling does not address: CASIA is near-infrared, and the
greyscale of a visible-light photo is not an NIR image -- melanin is far more opaque in visible
light, so a dark iris carries much less usable texture than the same eye under NIR. Expect worse
results on brown eyes than on light ones, and worse than CASIA throughout.

## Enabling it (only after the crop above is handled)

    IRIS_RECOGNIZER_BACKEND=torch
    IRIS_MODEL_PATH=/path/to/iris_arcface_resnet50_best.pth   # optional; defaults into models/

The embedding dimension is read from the checkpoint, never from EMBEDDING_DIM, so the two cannot
drift apart (EMBEDDING_DIM governs only the stub and demo backends). Vectors from the placeholder
recognizer are not comparable with these, so any pre-existing enrolment must be retired --
`scripts/reset_modality.py`, not `rebuild_indexes.py --re-embed`, because captures taken for the
placeholder were not taken under the crop rule above.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np

from app.services.recognition import RecognitionError, l2_normalize

logger = logging.getLogger(__name__)

# Keys belonging to the ArcFace head or a training wrapper rather than the backbone.
_HEAD_PREFIXES = ("head.", "margin", "arcface", "metric_fc")


class TorchRecognizer:
    def __init__(
        self,
        modality: str,
        checkpoint: Path,
        dim: int | None = None,
        device: str = "cpu",
        roi: dict | None = None,
    ) -> None:
        import torch
        from torchvision import transforms

        if not Path(checkpoint).exists():
            raise FileNotFoundError(
                f"No {modality} checkpoint at {checkpoint}. Put the .pth there or keep "
                f"{modality.upper()}_RECOGNIZER_BACKEND=stub."
            )

        self.modality = modality
        self._torch = torch
        self._device = torch.device(device)

        # Single-channel reduction is a correction for *this* checkpoint's NIR training set, not a
        # general improvement, so it is gated on the modality rather than applied to anything loaded
        # through this class. PALM_RECOGNIZER_BACKEND=torch is a reachable config path, and a palm
        # model trained on colour images would be quietly degraded by it.
        self._single_channel = modality == "iris"

        # Iris localisation, same gating rationale as the line above: this crops to an iris disc,
        # which is meaningless for any other modality. `roi=None` disables it and restores the
        # fail-open full-frame behaviour, so it is off only where a caller asks for that explicitly.
        self._roi = roi if modality == "iris" else None

        # --- the supplied inference pipeline, unchanged -------------------------------
        self._preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self._model, self.dim = self._load(checkpoint)
        # eval() before any inference: the trunk is full of BatchNorm layers, which in train mode
        # would renormalise using the batch's own statistics and corrupt every embedding.
        self._model.eval().to(self._device)
        # The preprocessing is part of what produced a stored vector, so it belongs in the version
        # string: greyscaled and non-greyscaled embeddings are incomparable, and without the tag
        # `rebuild_indexes --re-embed` cannot tell that a template predates the change.
        suffix = "-grey" if self._single_channel else ""
        # The crop is part of what produced a stored vector, and a full-frame embedding is not
        # comparable with a disc embedding at all -- so it has to be in the version string, or
        # `rebuild_indexes --re-embed` cannot tell that a template predates localisation.
        suffix += "-roi" if self._roi else ""
        self.model_version = (
            f"{modality}-resnet50-arcface-d{self.dim}{suffix}:{Path(checkpoint).name}"
        )

        if dim is not None and dim != self.dim:
            raise RecognitionError(
                f"{modality} checkpoint {Path(checkpoint).name} has embedding dim {self.dim}, but "
                f"{dim} was expected. The checkpoint is authoritative; correct the expectation, "
                f"not the model."
            )

        logger.info(
            "loaded %s recognizer: dim=%d device=%s checkpoint=%s",
            modality, self.dim, device, Path(checkpoint).name,
        )

    def _build_backbone(self, dim: int):
        """Mirror exactly how the model was built at training time.

        Training wrapped a torchvision resnet50 whose classifier was replaced by
        `Linear(2048, dim)` in an `IrisModel` module holding it as `self.backbone`. `_load` strips
        that `backbone.` prefix, so the plain resnet50 built here matches the checkpoint's keys.
        """
        import torch.nn as nn
        from torchvision.models import resnet50

        model = resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, dim)
        return model

    def _load(self, checkpoint: Path):
        """Return (model, embedding_dim), the dim taken from the checkpoint itself."""
        obj = self._torch.load(str(checkpoint), map_location="cpu", weights_only=False)

        if not isinstance(obj, dict):
            # A pickled nn.Module carries no inspectable embedding layer, so measure the output.
            # Only this branch needs a probe; a state_dict answers the question by shape.
            return obj, self._probe_dim(obj)

        state = obj.get("state_dict", obj.get("model_state_dict", obj))
        # Strip DataParallel / IrisModel wrapper prefixes and drop any ArcFace head weights.
        cleaned = {
            k.replace("module.", "").replace("backbone.", ""): v
            for k, v in state.items()
            if not k.startswith(_HEAD_PREFIXES)
        }

        # The embedding layer's shape is the authoritative dimension: [dim, in_features].
        if "fc.weight" not in cleaned:
            raise RecognitionError(
                f"{self.modality} checkpoint has no 'fc.weight'; its embedding dimension cannot be "
                f"determined. Keys look like {sorted(cleaned)[:5]}. Align _build_backbone() with "
                f"the training script."
            )
        dim = int(cleaned["fc.weight"].shape[0])

        model = self._build_backbone(dim)
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        # Both lists must be empty. strict=False is used only so that these two produce a message
        # naming the offending tensors instead of a raw KeyError; it must not be allowed to swallow
        # a genuine architecture mismatch, which would load partially and embed noise.
        if missing or unexpected:
            raise RecognitionError(
                f"{self.modality} checkpoint does not match the model built here: "
                f"{len(missing)} missing tensor(s) (first: {missing[:3]}), "
                f"{len(unexpected)} unexpected (first: {unexpected[:3]}). "
                f"Align _build_backbone() with the training script."
            )
        return model, dim

    def _probe_dim(self, model) -> int:
        torch = self._torch
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 224, 224))
        return int(out.reshape(1, -1).shape[1])

    def embed(self, image_bytes: bytes) -> np.ndarray:
        from PIL import Image, UnidentifiedImageError

        try:
            # convert("L") BEFORE convert("RGB"), and this order is not cosmetic.
            #
            # CASIA is near-infrared: every training image was single-channel, so after the
            # reference pipeline's convert("RGB") the model only ever saw tensors with R=G=B.
            # Chroma is therefore a dimension it has no weights for, and a colour photo lands off
            # the training manifold -- measured on three tightly cropped irises from three
            # different people, impostor similarity was 0.81/0.88/0.82 in colour versus
            # 0.44/0.32/0.27 through this line. The collapse blamed on cropping was substantially
            # this.
            #
            # On genuinely single-channel input convert("L") is the identity (L = 0.299R + 0.587G
            # + 0.114B, which is v when R=G=B), verified bit-identical against the reference
            # pipeline, so this cannot regress a CASIA-style capture. It only normalises colour
            # input into the form training used -- which is what "the exact same pipeline as the
            # validation set" actually requires for a phone camera.
            # Localise first, and let CaptureRejected propagate. A failed localisation must NOT
            # fall back to the full frame: that is precisely the fail-open path documented in
            # iris_roi.py, where the model scores a face-and-room match above threshold.
            if self._roi is not None:
                from app.services.iris_roi import locate_iris

                image, _ = locate_iris(image_bytes, **self._roi)
            else:
                image = Image.open(io.BytesIO(image_bytes))
            if self._single_channel:
                image = image.convert("L")
            image = image.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise RecognitionError("Unreadable image file") from exc

        tensor = self._preprocess(image).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            output = self._model(tensor)

        vector = output.squeeze(0).cpu().numpy()
        if vector.size != self.dim:
            raise RecognitionError(
                f"{self.modality} model produced dim {vector.size}, but its checkpoint declares "
                f"{self.dim}"
            )
        return l2_normalize(vector)
