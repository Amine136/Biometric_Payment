"""End-to-end till scenario.

The headline test is `test_seller_scans_customer_and_customer_is_charged`: it proves the
separation the whole architecture rests on -- the seller is authenticated by JWT, the payer is
resolved by biometrics, and they are different people.
"""

from __future__ import annotations

from tests.conftest import attach_card, gallery, make_image, register, upload, upload_many


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["recognizer_backend"] == "stub"


def test_register_login_and_me(client):
    register(client, "alice@example.com", "Alice")

    response = client.post(
        "/api/v1/auth/login", json={"email": "alice@example.com", "password": "password123"}
    )
    assert response.status_code == 200
    headers = {"Authorization": f"Bearer {response.json()['access_token']}"}

    me = client.get("/api/v1/auth/me", headers=headers).json()
    assert me["email"] == "alice@example.com"
    assert me["enrolled"] == {"iris": False, "palm": False}
    assert me["has_payment_method"] is False


def test_duplicate_email_is_rejected(client):
    register(client, "alice@example.com", "Alice")
    response = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Impostor", "email": "alice@example.com", "password": "password123"},
    )
    assert response.status_code == 409


def test_biometric_routes_require_authentication(client):
    assert client.post("/api/v1/iris/verify", files=upload(make_image(1))).status_code == 401
    assert client.get("/api/v1/palm/status").status_code == 401


def test_enroll_then_verify_a_different_capture_of_the_same_subject(client):
    _, headers = register(client, "alice@example.com", "Alice")

    enrolled = client.post(
        "/api/v1/iris/enroll", files=upload(make_image(1)), headers=headers
    )
    assert enrolled.status_code == 201, enrolled.text
    assert enrolled.json()["index_size"] == 1

    # A *different* capture of the same subject, not the same file re-uploaded.
    result = client.post(
        "/api/v1/iris/verify", files=upload(make_image(1, noise=0.05)), headers=headers
    ).json()

    assert result["outcome"] == "MATCHED"
    assert result["user"]["full_name"] == "Alice"
    assert result["similarity"] >= result["threshold"]


def test_verify_a_stranger_returns_no_match(client):
    _, headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/iris/enroll", files=upload(make_image(1)), headers=headers)

    result = client.post(
        "/api/v1/iris/verify", files=upload(make_image(999)), headers=headers
    ).json()

    assert result["outcome"] == "NO_MATCH"
    assert result["user"] is None


def test_iris_and_palm_enrolments_are_independent(client):
    _, headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/iris/enroll", files=upload(make_image(1)), headers=headers)

    assert client.get("/api/v1/iris/status", headers=headers).json()["enrolled"] is True
    assert client.get("/api/v1/palm/status", headers=headers).json()["enrolled"] is False
    # The iris subject must not be findable in the palm index.
    assert (
        client.post("/api/v1/palm/verify", files=upload(make_image(1)), headers=headers)
        .json()["outcome"]
        == "NO_MATCH"
    )


def test_reenrolment_replaces_the_previous_template(client):
    _, headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/iris/enroll", files=upload(make_image(1)), headers=headers)
    second = client.post("/api/v1/iris/enroll", files=upload(make_image(7)), headers=headers)

    assert second.json()["index_size"] == 1  # replaced, not appended
    assert (
        client.post("/api/v1/iris/verify", files=upload(make_image(1)), headers=headers)
        .json()["outcome"]
        == "NO_MATCH"
    )
    assert (
        client.post("/api/v1/iris/verify", files=upload(make_image(7)), headers=headers)
        .json()["outcome"]
        == "MATCHED"
    )


# --- the point of sale -------------------------------------------------------------


def test_seller_scans_customer_and_customer_is_charged(client):
    """THE test. Seller B is logged in; customer A is identified by iris alone and pays."""
    alice_id, alice_headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/iris/enroll", files=upload(make_image(1)), headers=alice_headers)
    attach_card(client, alice_headers)

    bob_id, bob_headers = register(client, "bob@shop.example.com", "Bob the Seller")

    response = client.post(
        "/api/v1/payment/charge",
        data={"modality": "iris", "amount_cents": 2500, "currency": "eur"},
        files=upload(make_image(1, noise=0.05)),  # a live scan of Alice's eye
        headers=bob_headers,                      # ...taken on Bob's phone
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["status"] == "succeeded"
    assert body["payer"]["id"] == alice_id       # charged: the scanned customer
    assert body["seller_id"] == bob_id           # credited: the logged-in seller
    assert body["amount_cents"] == 2500

    alice_history = client.get("/api/v1/payment/history", headers=alice_headers).json()
    bob_history = client.get("/api/v1/payment/history", headers=bob_headers).json()

    assert [t["role"] for t in alice_history] == ["payer"]
    assert alice_history[0]["counterparty_name"] == "Bob the Seller"
    assert [t["role"] for t in bob_history] == ["seller"]
    assert bob_history[0]["counterparty_name"] == "Alice"


def test_seller_is_never_charged_when_the_scan_matches_nobody(client):
    _, alice_headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/iris/enroll", files=upload(make_image(1)), headers=alice_headers)
    attach_card(client, alice_headers)

    _, bob_headers = register(client, "bob@shop.example.com", "Bob")
    attach_card(client, bob_headers)

    response = client.post(
        "/api/v1/payment/charge",
        data={"modality": "iris", "amount_cents": 2500},
        files=upload(make_image(999)),  # nobody
        headers=bob_headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "NO_MATCH"
    # Critically: no silent fallback to the authenticated seller.
    assert client.get("/api/v1/payment/history", headers=bob_headers).json() == []


def test_identified_customer_without_a_card_is_refused(client):
    _, alice_headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/palm/enroll", files=upload_many(gallery(2)), headers=alice_headers)
    # deliberately no attach_card

    _, bob_headers = register(client, "bob@shop.example.com", "Bob")

    response = client.post(
        "/api/v1/payment/charge",
        data={"modality": "palm", "amount_cents": 1500},
        files=upload(make_image(2, noise=0.03)),
        headers=bob_headers,
    )

    assert response.status_code == 402
    assert response.json()["detail"]["code"] == "NO_PAYMENT_METHOD"


def test_charge_rejects_unknown_modality_and_bad_amounts(client):
    _, headers = register(client, "bob@shop.example.com", "Bob")

    bad_modality = client.post(
        "/api/v1/payment/charge",
        data={"modality": "face", "amount_cents": 100},
        files=upload(make_image(1)),
        headers=headers,
    )
    assert bad_modality.status_code == 400

    zero = client.post(
        "/api/v1/payment/charge",
        data={"modality": "iris", "amount_cents": 0},
        files=upload(make_image(1)),
        headers=headers,
    )
    assert zero.status_code == 422


def test_revoked_enrolment_can_no_longer_pay(client):
    _, alice_headers = register(client, "alice@example.com", "Alice")
    client.post("/api/v1/iris/enroll", files=upload(make_image(1)), headers=alice_headers)
    attach_card(client, alice_headers)

    assert client.delete("/api/v1/iris/enroll", headers=alice_headers).status_code == 204

    _, bob_headers = register(client, "bob@shop.example.com", "Bob")
    response = client.post(
        "/api/v1/payment/charge",
        data={"modality": "iris", "amount_cents": 500},
        files=upload(make_image(1)),
        headers=bob_headers,
    )
    assert response.status_code == 404
