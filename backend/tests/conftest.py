from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Settings are read at import time, so the environment must be set before app modules load.
_TMP = Path(tempfile.mkdtemp(prefix="biopay-tests-"))
_EMPTY_ENV = _TMP / "empty.env"
_EMPTY_ENV.write_text("")

os.environ.update(
    # Point Settings at an empty env file: the suite must not inherit backend/.env. Otherwise
    # local tuning (a threshold, SEARCH_K, the real palm backend) leaks in and the tests measure
    # the developer's machine instead of the code. Everything the tests depend on is set here, and
    # anything absent falls back to the *code* default, which is what should be under test.
    ENV_FILE=str(_EMPTY_ENV),
    DATA_DIR=str(_TMP),
    DATABASE_URL=f"sqlite:///{_TMP / 'test.db'}",
    JWT_SECRET="test-secret",
    # Both modalities on the stub: these tests are about the policy around the recognizer, not the
    # recognizer. The real palm model has its own tests, skipped when torch is absent.
    RECOGNIZER_BACKEND="stub",
    PALM_RECOGNIZER_BACKEND="stub",
    IRIS_RECOGNIZER_BACKEND="stub",
    EMBEDDING_DIM="256",
    PAYMENT_PROVIDER="mock",
)

from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services import faiss_index  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    faiss_index.reset()
    for modality in ("iris", "palm"):
        path = _TMP / "indexes" / f"{modality}.index"
        path.unlink(missing_ok=True)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# --- synthetic biometrics ---------------------------------------------------------
# The stub recognizer is a thumbnail embedding, so "the same subject" means "visually similar
# image" and "a stranger" means "a structurally different image".


def make_image(seed: int, noise: float = 0.0, size: int = 128) -> bytes:
    """Deterministic pseudo-biometric image. Same seed => same subject."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, size=(size, size), dtype=np.uint8)
    if noise:
        jitter = np.random.default_rng(seed + 10_000).normal(0, noise * 255, base.shape)
        base = np.clip(base.astype(np.float32) + jitter, 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(base, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def upload(image_bytes: bytes, field: str = "image", name: str = "capture.png") -> dict:
    return {field: (name, io.BytesIO(image_bytes), "image/png")}


def upload_many(images: list[bytes], field: str = "images") -> list[tuple]:
    """Repeated multipart field, which is how a multi-capture gallery is submitted."""
    return [
        (field, (f"capture{i}.png", io.BytesIO(data), "image/png"))
        for i, data in enumerate(images)
    ]


def gallery(seed: int, count: int = 5) -> list[bytes]:
    """`count` slightly different captures of one synthetic subject.

    Palm enrolment requires a gallery (5 captures, at least 3 usable), matching how the real
    palmprint model was calibrated -- so palm tests cannot enrol from a single image.
    """
    return [make_image(seed, noise=0.01 * i) for i in range(count)]


# --- account helpers --------------------------------------------------------------


def register(client, email: str, name: str, password: str = "password123") -> tuple[int, dict]:
    response = client.post(
        "/api/v1/auth/register",
        json={"full_name": name, "email": email, "password": password},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return body["user"]["id"], {"Authorization": f"Bearer {body['access_token']}"}


def attach_card(client, headers: dict) -> None:
    assert client.post("/api/v1/payment/setup-intent", headers=headers).status_code == 200
    assert client.post("/api/v1/payment/confirm-card", json={}, headers=headers).status_code == 200
