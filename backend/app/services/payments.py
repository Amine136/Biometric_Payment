"""Payment provider seam -- same pattern as the recognizer.

`MockProvider` keeps the whole flow demoable with no network and no Stripe keys. `StripeProvider`
uses test mode. Note the prerequisite baked into both: an off-session charge needs a payment method
already attached, which is why card capture is part of enrolment, not of checkout.

No Stripe Connect: funds land in the single platform test account. The seller is recorded on the
transaction but is not paid out. Connect (Express onboarding + destination transfers) is the
documented upgrade path.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Protocol

from app.config import settings
from app.models import User


class PaymentError(RuntimeError):
    def __init__(self, message: str, code: str = "PAYMENT_FAILED") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ChargeResult:
    provider: str
    payment_id: str
    status: str  # "succeeded" | "failed"
    failure_reason: str | None = None


@dataclass(frozen=True)
class SetupIntentResult:
    provider: str
    client_secret: str
    customer_id: str


class PaymentProvider(Protocol):
    name: str

    def ensure_customer(self, user: User) -> str: ...
    def create_setup_intent(self, user: User) -> SetupIntentResult: ...
    def sync_payment_method(self, user: User) -> tuple[str, str, str] | None: ...
    def charge(self, user: User, amount_cents: int, currency: str, idempotency_key: str) -> ChargeResult: ...


class MockProvider:
    """Always succeeds. Offline demos and the whole test suite run on this."""

    name = "mock"

    def ensure_customer(self, user: User) -> str:
        return user.stripe_customer_id or f"cus_mock_{user.id}"

    def create_setup_intent(self, user: User) -> SetupIntentResult:
        return SetupIntentResult(
            provider=self.name,
            client_secret=f"seti_mock_{uuid.uuid4().hex}_secret",
            customer_id=self.ensure_customer(user),
        )

    def sync_payment_method(self, user: User) -> tuple[str, str, str] | None:
        return (f"pm_mock_{user.id}", "visa", "4242")

    def charge(
        self, user: User, amount_cents: int, currency: str, idempotency_key: str
    ) -> ChargeResult:
        if not user.has_payment_method:
            raise PaymentError("No payment method on file", code="NO_PAYMENT_METHOD")
        return ChargeResult(
            provider=self.name,
            payment_id=f"pi_mock_{uuid.uuid4().hex[:16]}",
            status="succeeded",
        )


class StripeProvider:
    """Stripe test mode. Requires STRIPE_SECRET_KEY (sk_test_...)."""

    name = "stripe"

    def __init__(self, secret_key: str) -> None:
        import stripe

        if not secret_key:
            raise ValueError("PAYMENT_PROVIDER=stripe but STRIPE_SECRET_KEY is empty")
        self._stripe = stripe
        self._stripe.api_key = secret_key

    def ensure_customer(self, user: User) -> str:
        if user.stripe_customer_id:
            return user.stripe_customer_id
        customer = self._stripe.Customer.create(email=user.email, name=user.full_name)
        user.stripe_customer_id = customer.id
        return customer.id

    def create_setup_intent(self, user: User) -> SetupIntentResult:
        customer_id = self.ensure_customer(user)
        intent = self._stripe.SetupIntent.create(
            customer=customer_id,
            usage="off_session",  # the customer will not be present when the till charges them
            payment_method_types=["card"],
        )
        return SetupIntentResult(
            provider=self.name, client_secret=intent.client_secret, customer_id=customer_id
        )

    def sync_payment_method(self, user: User) -> tuple[str, str, str] | None:
        """Pull the most recently attached card back from Stripe after the app confirms setup."""
        if not user.stripe_customer_id:
            return None
        methods = self._stripe.PaymentMethod.list(
            customer=user.stripe_customer_id, type="card", limit=1
        )
        if not methods.data:
            return None
        pm = methods.data[0]
        return (pm.id, pm.card.brand, pm.card.last4)

    def charge(
        self, user: User, amount_cents: int, currency: str, idempotency_key: str
    ) -> ChargeResult:
        if not (user.stripe_customer_id and user.stripe_payment_method_id):
            raise PaymentError("No payment method on file", code="NO_PAYMENT_METHOD")
        try:
            intent = self._stripe.PaymentIntent.create(
                amount=amount_cents,
                currency=currency,
                customer=user.stripe_customer_id,
                payment_method=user.stripe_payment_method_id,
                off_session=True,   # the customer only presented a palm, not a phone
                confirm=True,
                idempotency_key=idempotency_key,
            )
        except self._stripe.error.CardError as exc:  # declined, insufficient funds, 3DS required
            # A decline is a business outcome, not a crash: record the failure and let the seller
            # rescan or ask for another card.
            #
            # The PaymentIntent id has to come out of the error payload. CardError carries no
            # `payment_intent` attribute, so reading one off the exception silently yields "" and
            # leaves the failed row untraceable in the Stripe dashboard.
            error_body = (exc.json_body or {}).get("error", {})
            failed_intent = error_body.get("payment_intent") or {}
            return ChargeResult(
                provider=self.name,
                payment_id=failed_intent.get("id", "") or "",
                status="failed",
                failure_reason=exc.user_message or str(exc),
            )
        except self._stripe.error.StripeError as exc:
            raise PaymentError(str(exc)) from exc

        return ChargeResult(
            provider=self.name,
            payment_id=intent.id,
            status="succeeded" if intent.status == "succeeded" else "failed",
            failure_reason=None if intent.status == "succeeded" else intent.status,
        )


_provider: PaymentProvider | None = None


def get_provider() -> PaymentProvider:
    global _provider
    if _provider is None:
        if settings.payment_provider.lower() == "stripe":
            _provider = StripeProvider(settings.stripe_secret_key)
        else:
            _provider = MockProvider()
    return _provider


def reset_provider() -> None:
    global _provider
    _provider = None
