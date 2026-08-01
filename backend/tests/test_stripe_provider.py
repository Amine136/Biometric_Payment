"""StripeProvider without touching Stripe.

The whole demo runs on `MockProvider`, so these paths would otherwise ship unexercised. A real
decline is the case that matters: it must be recorded as a failed transaction the seller can act
on, never raised as a 500, and it must keep the PaymentIntent id so the row can be traced in the
Stripe dashboard.

The provider holds its Stripe client on `self._stripe`, so a fake can be swapped in after
construction. Exception *classes* come from the real library, because the provider catches
`self._stripe.error.CardError` and the `except` clause has to match.
"""

from __future__ import annotations

import types

import pytest
import stripe as real_stripe

from app.models import User
from app.services.payments import PaymentError, StripeProvider


def carded_user() -> User:
    """A user who has already completed the SetupIntent step, so a charge is allowed to proceed."""
    return User(
        full_name="Alice Customer",
        email="alice@example.com",
        phone="+21600000001",
        password_hash="x",
        stripe_customer_id="cus_test_1",
        stripe_payment_method_id="pm_test_1",
    )


def provider_with(payment_intent_namespace) -> StripeProvider:
    provider = StripeProvider("sk_test_dummy")
    provider._stripe = types.SimpleNamespace(
        error=real_stripe.error,
        PaymentIntent=payment_intent_namespace,
    )
    return provider


def test_a_decline_is_recorded_not_raised():
    """Stripe signals a decline by raising; the till needs a `failed` row, not an exception."""
    body = {
        "error": {
            "code": "card_declined",
            "message": "Your card was declined.",
            "payment_intent": {"id": "pi_declined_1", "status": "requires_payment_method"},
        }
    }

    def create(**_kwargs):
        raise real_stripe.error.CardError(
            "Your card was declined.", param=None, code="card_declined", json_body=body
        )

    result = provider_with(types.SimpleNamespace(create=create)).charge(
        carded_user(), 2500, "eur", "idem-1"
    )

    assert result.status == "failed"
    assert result.failure_reason  # something showable to the seller
    # Recovered from the error payload. CardError has no `payment_intent` attribute, so reading one
    # off the exception would leave this empty and the failure untraceable.
    assert result.payment_id == "pi_declined_1"


def test_a_decline_without_an_intent_in_the_payload_still_records():
    """Not every decline carries a PaymentIntent; that must not break the failure path."""

    def create(**_kwargs):
        raise real_stripe.error.CardError("No good", param=None, code="card_declined")

    result = provider_with(types.SimpleNamespace(create=create)).charge(
        carded_user(), 2500, "eur", "idem-2"
    )

    assert result.status == "failed"
    assert result.payment_id == ""


def test_a_successful_charge_reports_the_intent_id():
    def create(**_kwargs):
        return types.SimpleNamespace(id="pi_ok_1", status="succeeded")

    result = provider_with(types.SimpleNamespace(create=create)).charge(
        carded_user(), 2500, "eur", "idem-3"
    )

    assert result.status == "succeeded"
    assert result.payment_id == "pi_ok_1"
    assert result.failure_reason is None


def test_an_intent_needing_further_action_is_not_reported_as_paid():
    """`requires_action` means 3DS: off-session there is nobody to complete it, so it is a failure."""

    def create(**_kwargs):
        return types.SimpleNamespace(id="pi_3ds_1", status="requires_action")

    result = provider_with(types.SimpleNamespace(create=create)).charge(
        carded_user(), 2500, "eur", "idem-4"
    )

    assert result.status == "failed"
    assert result.failure_reason == "requires_action"


def test_infrastructure_errors_surface_as_payment_errors():
    """An API or auth problem is ours, not the customer's -- it must not look like a decline."""

    def create(**_kwargs):
        raise real_stripe.error.AuthenticationError("bad key")

    with pytest.raises(PaymentError):
        provider_with(types.SimpleNamespace(create=create)).charge(
            carded_user(), 2500, "eur", "idem-5"
        )


def test_a_user_with_no_card_is_refused_before_calling_stripe():
    """The distinct NO_PAYMENT_METHOD code is what tells the seller to send them to enrol."""

    def create(**_kwargs):  # pragma: no cover - must never run
        raise AssertionError("Stripe was called for a user with no payment method")

    user = carded_user()
    user.stripe_payment_method_id = None

    with pytest.raises(PaymentError) as caught:
        provider_with(types.SimpleNamespace(create=create)).charge(user, 2500, "eur", "idem-6")

    assert caught.value.code == "NO_PAYMENT_METHOD"


def test_an_empty_secret_key_fails_loudly_at_construction():
    """Better a startup error than every charge failing at the till."""
    with pytest.raises(ValueError):
        StripeProvider("")
