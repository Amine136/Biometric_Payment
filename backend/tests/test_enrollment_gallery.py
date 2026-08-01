"""Multi-capture enrolment and the capture-rejection contract.

Runs on the stub recognizer, so these are about the orchestration around the model: gallery size,
all-or-nothing writes, and the shape of the error the app branches on.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.services import faiss_index
from app.services.recognition import CaptureRejected, l2_normalize, reset_recognizers
from tests.conftest import gallery, make_image, register, upload, upload_many


def test_palm_enrolment_stores_the_whole_gallery(client):
    _, headers = register(client, "alice@example.com", "Alice")

    response = client.post(
        "/api/v1/palm/enroll", files=upload_many(gallery(2, count=5)), headers=headers
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["gallery_size"] == 5
    assert body["submitted"] == 5
    assert len(body["template_ids"]) == 5
    assert body["rejected"] == []
    # Every capture is its own index entry: that is what makes best-of-K scoring possible.
    assert body["index_size"] == 5
    assert faiss_index.size("palm") == 5


def test_status_reports_the_gallery_and_what_is_expected(client):
    _, headers = register(client, "alice@example.com", "Alice")

    before = client.get("/api/v1/palm/status", headers=headers).json()
    assert before["enrolled"] is False
    assert before["gallery_size"] == 0
    # The app needs these to drive the capture flow rather than hardcoding "5".
    assert before["expected_captures"] == 5
    assert before["min_usable_captures"] == 3

    client.post("/api/v1/palm/enroll", files=upload_many(gallery(2)), headers=headers)

    after = client.get("/api/v1/palm/status", headers=headers).json()
    assert after["enrolled"] is True
    assert after["gallery_size"] == 5


def test_too_few_palm_captures_writes_nothing(client):
    """All-or-nothing. A short gallery would not fail here, it would fail later at the till."""
    _, headers = register(client, "alice@example.com", "Alice")

    response = client.post(
        "/api/v1/palm/enroll", files=upload_many(gallery(2, count=2)), headers=headers
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "INSUFFICIENT_CAPTURES"
    assert detail["required"] == 3
    assert detail["usable"] == 2

    assert client.get("/api/v1/palm/status", headers=headers).json()["enrolled"] is False
    assert faiss_index.size("palm") == 0


def test_an_oversized_batch_is_refused_before_any_embedding(client):
    """Every upload is embedded to find out if it is usable, so the count must be capped first."""
    _, headers = register(client, "alice@example.com", "Alice")

    response = client.post(
        "/api/v1/palm/enroll", files=upload_many(gallery(2, count=11)), headers=headers
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "TOO_MANY_CAPTURES"
    assert faiss_index.size("palm") == 0


def test_re_enrolment_replaces_the_whole_gallery(client):
    """Not append. Mixing two models' vectors, or two hands, in one identity is how a gallery
    quietly stops meaning one person."""
    _, headers = register(client, "alice@example.com", "Alice")

    first = client.post(
        "/api/v1/palm/enroll", files=upload_many(gallery(2)), headers=headers
    ).json()
    second = client.post(
        "/api/v1/palm/enroll", files=upload_many(gallery(9)), headers=headers
    ).json()

    assert second["gallery_size"] == 5
    assert faiss_index.size("palm") == 5
    assert set(first["template_ids"]).isdisjoint(second["template_ids"])


def test_revoke_removes_every_capture(client):
    _, headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/palm/enroll", files=upload_many(gallery(2)), headers=headers)
    assert faiss_index.size("palm") == 5

    assert client.delete("/api/v1/palm/enroll", headers=headers).status_code == 204

    assert faiss_index.size("palm") == 0
    assert client.get("/api/v1/palm/status", headers=headers).json()["gallery_size"] == 0


def test_single_image_field_still_works(client):
    """Iris is single-capture, and existing clients post `image` rather than `images`."""
    _, headers = register(client, "alice@example.com", "Alice")

    response = client.post("/api/v1/iris/enroll", files=upload(make_image(1)), headers=headers)

    assert response.status_code == 201, response.text
    assert response.json()["gallery_size"] == 1


# --- the capture-rejection contract ----------------------------------------------


class _RejectingRecognizer:
    """Stands in for the real palm model to exercise the quality-gate path without torch."""

    modality = "palm"
    dim = 256
    model_version = "rejecting-test-double"

    def __init__(self, reason: str = "no_border_anchor") -> None:
        self.reason = reason

    def embed(self, image_bytes: bytes) -> np.ndarray:
        raise CaptureRejected(
            self.reason,
            "Let the wrist and forearm run off the bottom edge.",
            {"radius": 41.5, "bg_frac": 0.2, "contact": 0.0, "secret": "not surfaced"},
        )


@pytest.fixture
def rejecting_palm():
    from app.services import recognition

    recognition._registry["palm"] = _RejectingRecognizer()
    yield
    reset_recognizers()


def test_rejected_capture_returns_a_branchable_code(client, rejecting_palm):
    """The app must be able to give specific retry guidance, so `reason` travels as its own field.

    Before this, capture failures were raised as a bare string and `data['detail']['code']` -- the
    envelope the app reads -- was undefined for them.
    """
    _, headers = register(client, "alice@example.com", "Alice")

    response = client.post("/api/v1/palm/verify", files=upload(make_image(1)), headers=headers)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "CAPTURE_REJECTED"
    assert detail["reason"] == "no_border_anchor"
    assert "bottom edge" in detail["message"]
    # Measured geometry is surfaced for camera recalibration -- and only the geometry.
    assert detail["info"]["radius"] == 41.5
    assert "secret" not in detail["info"]


def test_a_rejected_scan_at_the_till_is_not_a_failed_payment(client, rejecting_palm):
    """Nothing was identified, so there is nothing to charge and no transaction may be recorded."""
    _, seller_headers = register(client, "bob@shop.example.com", "Bob")

    response = client.post(
        "/api/v1/payment/charge",
        data={"modality": "palm", "amount_cents": 1500},
        files=upload(make_image(1)),
        headers=seller_headers,
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "CAPTURE_REJECTED"
    # Critically: no transaction, and above all no fallback to charging the seller.
    assert client.get("/api/v1/payment/history", headers=seller_headers).json() == []


def test_enrolment_reports_rejects_it_survived(client):
    """Enrolment can succeed with some captures rejected; the user should still be told."""
    from app.services import recognition

    calls = {"n": 0}
    real = recognition.get_recognizer("palm")

    class _PartiallyRejecting:
        modality, dim, model_version = "palm", real.dim, "partial-test-double"

        def embed(self, image_bytes: bytes) -> np.ndarray:
            calls["n"] += 1
            if calls["n"] <= 2:  # first two captures fail a gate
                raise CaptureRejected("palm_too_small", "Move your hand closer.", {"radius": 9.0})
            vector = np.zeros(self.dim, dtype=np.float32)
            vector[calls["n"]] = 1.0
            return l2_normalize(vector)

    recognition._registry["palm"] = _PartiallyRejecting()
    try:
        _, headers = register(client, "alice@example.com", "Alice")
        response = client.post(
            "/api/v1/palm/enroll", files=upload_many(gallery(2)), headers=headers
        )

        assert response.status_code == 201, response.text
        body = response.json()
        assert body["gallery_size"] == 3  # exactly the minimum
        assert body["submitted"] == 5
        assert [r["reason"] for r in body["rejected"]] == ["palm_too_small"] * 2
        assert [r["index"] for r in body["rejected"]] == [0, 1]
    finally:
        reset_recognizers()


def test_check_accepts_a_good_capture_and_stores_nothing(client):
    """The endpoint exists so enrolment can refuse a capture as it is taken, not five shots later.

    Storing nothing is the whole contract: it runs before the user has committed to anything.
    """
    _, headers = register(client, "alice@example.com", "Alice")

    response = client.post(
        "/api/v1/palm/check", files=upload(make_image(3)), headers=headers
    )

    assert response.status_code == 200, response.text
    assert response.json()["ok"] is True
    # Nothing written: no template, no gallery, no index entry.
    assert client.get("/api/v1/palm/status", headers=headers).json()["enrolled"] is False
    assert faiss_index.size("palm") == 0


def test_check_reports_the_same_reason_enrolment_would(client, rejecting_palm):
    """The point of checking per capture is that it predicts the enrolment result.

    Both paths go through the same recognizer, so a capture the check accepts cannot be one the
    gallery upload then refuses -- pinned here by asserting the two produce the same reason.
    """
    _, headers = register(client, "alice@example.com", "Alice")

    checked = client.post("/api/v1/palm/check", files=upload(make_image(3)), headers=headers)
    enrolled = client.post(
        "/api/v1/palm/enroll", files=upload_many(gallery(3)), headers=headers
    )

    assert checked.status_code == 422
    detail = checked.json()["detail"]
    assert detail["code"] == "CAPTURE_REJECTED"
    assert detail["reason"] == "no_border_anchor"
    # And the same reason comes back from the real enrolment path.
    assert enrolled.status_code == 422
    assert {r["reason"] for r in enrolled.json()["detail"]["rejected"]} == {detail["reason"]}


def test_check_requires_authentication(client):
    """Unauthenticated callers must not get a free oracle for probing capture quality."""
    assert client.post("/api/v1/palm/check", files=upload(make_image(3))).status_code == 401
