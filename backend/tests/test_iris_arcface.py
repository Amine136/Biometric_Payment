"""Tests for the real iris recognizer (ResNet50 + ArcFace, CASIA).

Skipped when torch or the checkpoint are absent, so the suite still runs on a machine without them.

Scope note, deliberately narrow -- and narrower than it looks. These check the **integration
contract**: that the checkpoint loads with no missing or unexpected tensors, that the embedding
dimension is read from the checkpoint rather than from EMBEDDING_DIM, that output is a unit-norm
float32 512-vector, and -- the one that matters most -- that this class reproduces the supplied
reference inference pipeline *exactly*.

They do NOT assert recognition accuracy, and cannot: there are no real cropped CASIA-style irises
here to measure with. Worse, this model is known to collapse on out-of-distribution input (see
scripts/iris_diagnostics.py), so any "discrimination" a synthetic image showed would be an artefact
of the generator. Accuracy is a property of the checkpoint, and is measured with
`scripts/iris_diagnostics.py` on real cropped captures.
"""

from __future__ import annotations

import io

import numpy as np
import pytest

from app.config import settings

pytest.importorskip("torch", reason="torch not installed")

from app.services.recognition import RecognitionError  # noqa: E402
from app.services.torch_recognizer import TorchRecognizer  # noqa: E402

pytestmark = pytest.mark.skipif(
    not settings.iris_model_path.exists(),
    reason="iris checkpoint not present",
)


def textured_image(seed: int, size: tuple[int, int] = (400, 300)) -> bytes:
    """A textured colour JPEG. Texture matters: a flat fill would hide resize/interpolation
    differences, and independent channels matter for the greyscale-reduction tests below."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    array = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def grey_image(seed: int, size: tuple[int, int] = (400, 300)) -> bytes:
    """A single-channel JPEG -- the shape CASIA ships, near-infrared having no colour."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    array = rng.integers(0, 255, size=(size[1], size[0]), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array, mode="L").save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def recognizer() -> TorchRecognizer:
    return TorchRecognizer(modality="iris", checkpoint=settings.iris_model_path)


def test_dim_comes_from_the_checkpoint_not_the_setting(recognizer):
    """EMBEDDING_DIM governs only stub/demo. Reading it here would cap a 512-d model at 256."""
    assert recognizer.dim == 512
    assert recognizer.dim != settings.embedding_dim


def test_embedding_is_a_unit_norm_float32_vector(recognizer):
    vector = recognizer.embed(textured_image(1))
    assert vector.shape == (recognizer.dim,)
    assert vector.dtype == np.float32
    # Unit norm is the seam's contract: FAISS IndexFlatIP gives cosine only if this holds.
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)


def test_embedding_is_deterministic(recognizer):
    """eval() must be in force -- in train mode the trunk's BatchNorm would use batch statistics."""
    image = textured_image(2)
    assert float(recognizer.embed(image) @ recognizer.embed(image)) == pytest.approx(1.0, abs=1e-6)


def test_unreadable_bytes_raise_recognition_error(recognizer):
    with pytest.raises(RecognitionError):
        recognizer.embed(b"this is not an image")


def test_model_version_names_the_checkpoint(recognizer):
    # Stored on every template, so a swapped checkpoint is traceable after the fact.
    # "-grey" records the single-channel reduction: it changes every vector, so templates written
    # before and after it are incomparable and the version string has to say so.
    assert recognizer.model_version == (
        f"iris-resnet50-arcface-d512-grey:{settings.iris_model_path.name}"
    )


def test_colour_input_is_reduced_to_a_single_channel(recognizer):
    """CASIA is near-infrared, so training only ever saw R=G=B tensors.

    `embed()` therefore forces one channel before expanding back to three. Without it a colour photo
    is off-distribution and unrelated irises collapse together (0.81/0.88/0.82 impostor similarity in
    colour versus 0.44/0.32/0.27 through the reduction, on three tightly cropped real irises).

    Asserted as an equivalence rather than by inspecting pixels: whatever `embed()` does to a colour
    image must equal what it does to that image's own luminance, which is only true if the colour was
    discarded.

    The negative control is the half that catches a silent revert. Deleting the reduction leaves the
    first assertion passing on any low-saturation image, so this also runs the *bare* pipeline -- the
    supplied `convert("RGB")` with no reduction -- and requires it to disagree. If those two ever
    converge, either the line is gone or the test image has no chroma left to lose.
    """
    import torch
    from PIL import Image
    from torchvision import transforms

    colour = textured_image(6)
    luminance = io.BytesIO()
    Image.open(io.BytesIO(colour)).convert("L").save(luminance, "PNG")

    reduced = recognizer.embed(colour)
    assert float(reduced @ recognizer.embed(luminance.getvalue())) == pytest.approx(1.0, abs=1e-5)

    spec_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    with torch.no_grad():
        spec = recognizer._model(
            spec_transform(Image.open(io.BytesIO(colour)).convert("RGB")).unsqueeze(0)
        )
    spec = spec.cpu().numpy().astype(np.float32).reshape(-1)
    spec /= np.linalg.norm(spec)
    assert np.abs(spec - reduced).max() > 1e-3, (
        "the bare convert('RGB') pipeline produced the same vector as embed() -- the single-channel "
        "reduction is not being applied"
    )


def test_matches_the_reference_pipeline_exactly(recognizer):
    """The whole integration rests on this.

    The supplied inference pipeline is reconstructed here verbatim -- an `IrisModel` wrapper holding
    the backbone, `load_state_dict` at its default strict=True, `F.normalize` inside `forward` -- and
    must produce the same vector as `embed()`. Our load path differs deliberately (it strips the
    `backbone.` prefix and loads a bare resnet50, and normalises the output array instead of inside
    forward); both differences should be identity-preserving, and this is what proves it rather than
    assuming it. A mismatch would not raise anywhere in production: it would silently shift every
    embedding, and every match would fail for reasons no log would explain.

    strict=True on the reference load is itself half the test -- it fails if the key names our
    `_build_backbone` targets are not the checkpoint's own.

    Fed SINGLE-CHANNEL images, deliberately, and that is a substantive part of the claim rather than
    a convenience. `embed()` adds a convert("L") the reference lacks, which on single-channel input is
    the identity (L = 0.299R + 0.587G + 0.114B collapses to v when R=G=B) -- so on the data this model
    was actually trained on, the two pipelines must agree bit-for-bit, and they do. On colour input
    they must not; that is
    `test_colour_input_is_reduced_to_a_single_channel`. Both properties together are the guarantee:
    nothing about CASIA-shaped input changed, and colour input is corrected.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as models
    from PIL import Image
    from torchvision import transforms

    reference_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    backbone = models.resnet50(weights=None)
    backbone.fc = nn.Linear(backbone.fc.in_features, 512)

    class IrisModel(nn.Module):
        def __init__(self, backbone: nn.Module) -> None:
            super().__init__()
            self.backbone = backbone

        def forward(self, x):
            return F.normalize(self.backbone(x), p=2, dim=1)

    device = torch.device("cpu")
    reference = IrisModel(backbone).to(device)
    reference.load_state_dict(torch.load(settings.iris_model_path, map_location=device))
    reference.eval()

    for seed in (3, 4, 5):
        image_bytes = grey_image(seed)
        with torch.no_grad():
            expected = reference(
                reference_transform(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
                .unsqueeze(0)
                .to(device)
            )
        expected = expected.cpu().numpy().astype(np.float32).reshape(-1)
        actual = recognizer.embed(image_bytes)
        # float32 epsilon, not a tolerance for genuine divergence.
        assert np.abs(expected - actual).max() < 1e-6
        assert float(expected @ actual) == pytest.approx(1.0, abs=1e-6)
