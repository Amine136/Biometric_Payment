"""Tests for AI Agent endpoints and services."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_merchant_check_endpoint(client: TestClient):
    response = client.post(
        "/api/v1/agents/merchant-check",
        json={"url": "https://stripe.com"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "url" in data
    assert "prediction" in data
    assert "report" in data
    assert data["url"] == "https://stripe.com"


def test_security_check_endpoint(client: TestClient):
    payload = {
        "step": 1.0,
        "transaction_type": "TRANSFER",
        "amount": 500.0,
        "oldbalanceOrg": 2000.0,
        "newbalanceOrig": 1500.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 500.0
    }
    response = client.post("/api/v1/agents/security-check", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "fraud_probability" in data
    assert "llm_response" in data
    assert isinstance(data["fraud_probability"], float)


def test_chat_agent_router_endpoint(client: TestClient):
    # Test intent router with comparison query
    payload = {
        "prompt": "Compare Visa vs Mastercard vs PayPal"
    }
    response = client.post("/api/v1/agents/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "intent" in data
    assert data["intent"] in ("COMPARISON", "PAYMENT_KNOWLEDGE", "MERCHANT_RISK", "SECURITY")
    assert "response" in data


def test_chat_agent_empty_prompt(client: TestClient):
    response = client.post("/api/v1/agents/chat", json={"prompt": "  "})
    assert response.status_code == 400
