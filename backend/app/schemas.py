"""Pydantic request/response models."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    phone: str | None = Field(default=None, max_length=32)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class CardOut(BaseModel):
    brand: str | None = None
    last4: str | None = None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    full_name: str
    email: EmailStr
    phone: str | None
    created_at: dt.datetime


class MeOut(UserOut):
    has_payment_method: bool
    card: CardOut
    enrolled: dict[str, bool]


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# --- biometrics ------------------------------------------------------------------


class RejectedCaptureOut(BaseModel):
    """A capture that failed a quality gate. `reason` is stable and meant to be branched on."""

    index: int
    reason: str
    message: str


class EnrollOut(BaseModel):
    modality: str
    # The newest capture, kept so existing clients keep working; `template_ids` is the gallery.
    template_id: int
    template_ids: list[int] = Field(default_factory=list)
    gallery_size: int = 1
    submitted: int = 1
    # Captures that failed a gate. Enrolment can succeed with some rejected, as long as enough
    # passed -- the app should still show these so the user knows their capture technique is
    # marginal before it costs them a sale.
    rejected: list[RejectedCaptureOut] = Field(default_factory=list)
    model_version: str
    dim: int
    enrolled_at: dt.datetime
    index_size: int


class EnrollStatusOut(BaseModel):
    modality: str
    enrolled: bool
    gallery_size: int = 0
    expected_captures: int = 1
    min_usable_captures: int = 1
    enrolled_at: dt.datetime | None = None
    model_version: str | None = None


class CaptureCheckOut(BaseModel):
    """One capture ran through the quality gates and nothing was stored.

    Only the accepted case comes back as a body; a rejection is the usual CAPTURE_REJECTED envelope,
    so the app parses it with the same code it already uses for a failed enrolment.
    """

    modality: str
    ok: bool = True
    info: dict[str, float | int | bool] = {}


class IdentifiedUser(BaseModel):
    id: int
    full_name: str
    has_payment_method: bool


class VerifyOut(BaseModel):
    """Note: `user` is whoever the *scan* points to, which is generally not the caller."""

    outcome: str
    matched: bool
    user: IdentifiedUser | None = None
    similarity: float
    threshold: float
    runner_up_similarity: float | None = None


# --- payments --------------------------------------------------------------------


class SetupIntentOut(BaseModel):
    provider: str
    client_secret: str
    customer_id: str


class ConfirmCardRequest(BaseModel):
    payment_method_id: str | None = None
    brand: str | None = None
    last4: str | None = Field(default=None, max_length=4)


class ChargeOut(BaseModel):
    transaction_id: int
    status: str
    amount_cents: int
    currency: str
    modality: str
    similarity: float
    payer: IdentifiedUser
    seller_id: int
    card: CardOut
    provider_payment_id: str | None = None
    created_at: dt.datetime


class TransactionOut(BaseModel):
    id: int
    role: str  # "payer" | "seller" -- which side the requesting user was on
    counterparty_name: str
    amount_cents: int
    currency: str
    modality_used: str
    status: str
    created_at: dt.datetime
