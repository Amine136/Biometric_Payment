"""ORM models.

Two deliberate departures from the source architecture report:

1. Embeddings live in their own table, not as nullable columns on `users`. A user may enrol one
   modality, both, or re-enrol later; a flat column cannot express that or keep history.
2. There is no `bank_account` column. Card details never touch this database -- only the Stripe
   customer / payment-method references do.
"""

from __future__ import annotations

import datetime as dt
import enum

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Modality(str, enum.Enum):
    IRIS = "iris"
    PALM = "palm"


class TransactionStatus(str, enum.Enum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    phone: Mapped[str | None] = mapped_column(String(32), default=None)
    password_hash: Mapped[str] = mapped_column(String(255))

    stripe_customer_id: Mapped[str | None] = mapped_column(String(64), default=None)
    stripe_payment_method_id: Mapped[str | None] = mapped_column(String(64), default=None)
    card_brand: Mapped[str | None] = mapped_column(String(32), default=None)
    card_last4: Mapped[str | None] = mapped_column(String(4), default=None)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    templates: Mapped[list[BiometricTemplate]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )

    @property
    def has_payment_method(self) -> bool:
        return bool(self.stripe_payment_method_id)


class BiometricTemplate(Base):
    """One enrolled biometric. This table is the source of truth; FAISS indexes are a
    rebuildable cache derived from it (see services.faiss_index.rebuild_index)."""

    __tablename__ = "biometric_templates"
    __table_args__ = (UniqueConstraint("modality", "faiss_id", name="uq_modality_faiss_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    modality: Mapped[str] = mapped_column(String(8), index=True)

    vector: Mapped[bytes] = mapped_column(LargeBinary)  # float32, L2-normalised
    dim: Mapped[int] = mapped_column(Integer)
    faiss_id: Mapped[int] = mapped_column(Integer, index=True)

    image_path: Mapped[str | None] = mapped_column(String(255), default=None)
    model_version: Mapped[str] = mapped_column(String(64), default="unknown")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    user: Mapped[User] = relationship(back_populates="templates")


class Transaction(Base):
    """A sale has two sides resolved by two completely different mechanisms:
    the payer comes from the biometric search, the seller from the JWT session."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(primary_key=True)
    payer_user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    seller_user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)

    amount_cents: Mapped[int] = mapped_column(Integer)
    currency: Mapped[str] = mapped_column(String(3), default="eur")

    modality_used: Mapped[str] = mapped_column(String(8))
    match_similarity: Mapped[float] = mapped_column(Float)

    status: Mapped[str] = mapped_column(String(16), default=TransactionStatus.PENDING.value)
    provider: Mapped[str] = mapped_column(String(16), default="mock")
    provider_payment_id: Mapped[str | None] = mapped_column(String(128), default=None)
    failure_reason: Mapped[str | None] = mapped_column(String(255), default=None)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    payer: Mapped[User] = relationship(foreign_keys=[payer_user_id])
    seller: Mapped[User] = relationship(foreign_keys=[seller_user_id])
