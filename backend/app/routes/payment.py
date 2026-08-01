"""Payment: the point of sale.

The seller is logged in, keys in an amount and scans the customer. Identification and the charge
happen inside one request on purpose. If the client identified first and charged second, a caller
could charge an identity it never scanned -- the match result must never round-trip through the
client.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import Modality, Transaction, TransactionStatus, User
from app.routes.biometrics import _read_image, capture_rejected_http
from app.schemas import (
    CardOut,
    ChargeOut,
    ConfirmCardRequest,
    IdentifiedUser,
    SetupIntentOut,
    TransactionOut,
)
from app.security import get_current_user
from app.services import enrollment
from app.services.identification import MatchOutcome, identify
from app.services.payments import PaymentError, get_provider
from app.services.recognition import CaptureRejected, RecognitionError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/payment", tags=["payment"])

MAX_AMOUNT_CENTS = 1_000_000  # 10 000.00 -- a sanity ceiling for a demo till


@router.post("/setup-intent", response_model=SetupIntentOut)
def create_setup_intent(
    current: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> SetupIntentOut:
    """Client secret so the app can attach a card during enrolment.

    This must happen *before* any biometric payment: an off-session charge fails outright when the
    identified customer has no payment method on file.
    """
    try:
        result = get_provider().create_setup_intent(current)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Payment provider error: {exc}") from exc
    current.stripe_customer_id = result.customer_id
    db.commit()
    return SetupIntentOut(**result.__dict__)


@router.post("/confirm-card", response_model=CardOut)
def confirm_card(
    payload: ConfirmCardRequest,
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CardOut:
    """Called by the app after the card sheet succeeds, to persist the saved method."""
    provider = get_provider()
    if payload.payment_method_id:
        current.stripe_payment_method_id = payload.payment_method_id
        current.card_brand = payload.brand
        current.card_last4 = payload.last4
    else:
        synced = provider.sync_payment_method(current)
        if synced is None:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, "No payment method found for this customer"
            )
        current.stripe_payment_method_id, current.card_brand, current.card_last4 = synced

    db.commit()
    return CardOut(brand=current.card_brand, last4=current.card_last4)


@router.post("/charge", response_model=ChargeOut)
async def charge(
    modality: str = Form(...),
    amount_cents: int = Form(..., gt=0),
    currency: str = Form(default=""),
    image: UploadFile = File(...),
    seller: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChargeOut:
    """Identify the customer from the scan and charge them, crediting the sale to the seller."""
    if modality not in (Modality.IRIS.value, Modality.PALM.value):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            {"code": "UNKNOWN_MODALITY", "message": f"Unknown modality {modality!r}"},
        )
    if amount_cents > MAX_AMOUNT_CENTS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            {"code": "AMOUNT_TOO_LARGE", "message": "Amount exceeds the allowed maximum"},
        )

    data = await _read_image(image)
    try:
        vector = enrollment.embed_image(modality, data)
    except CaptureRejected as exc:
        # A rejected capture is not a failed payment: nothing was identified, so there is nothing
        # to charge and no transaction is recorded. The seller reframes and scans again.
        #
        # Logged with its geometry because no transaction row is written: without this line a
        # refused sale leaves no trace at all beyond a 422 in the access log, and there is no way
        # to tell a badly framed scan from a mis-tuned gate afterwards.
        logger.info("charge(%s): capture rejected %s %s", modality, exc.reason, exc.info)
        raise capture_rejected_http(exc) from exc
    except RecognitionError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            {"code": "UNREADABLE_IMAGE", "message": str(exc)},
        ) from exc

    # --- who is paying? biometrics alone decide, never `seller` ---------------------
    match = identify(db, modality, vector)
    if match.outcome is MatchOutcome.AMBIGUOUS:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            {
                "code": "AMBIGUOUS",
                "message": "Several enrolled people match this scan; payment refused.",
                "similarity": match.similarity,
                "runner_up_similarity": match.runner_up_similarity,
            },
        )
    if not match.matched or match.user is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            {
                "code": "NO_MATCH",
                "message": "No enrolled customer matches this scan.",
                "similarity": match.similarity,
                "threshold": match.threshold,
            },
        )

    payer = match.user
    if not payer.has_payment_method:
        raise HTTPException(
            status.HTTP_402_PAYMENT_REQUIRED,
            {
                "code": "NO_PAYMENT_METHOD",
                "message": f"{payer.full_name} has no card on file.",
            },
        )

    # --- record the intent before touching the provider ----------------------------
    transaction = Transaction(
        payer_user_id=payer.id,
        seller_user_id=seller.id,
        amount_cents=amount_cents,
        currency=(currency or settings.default_currency).lower(),
        modality_used=modality,
        match_similarity=match.similarity,
        status=TransactionStatus.PENDING.value,
        provider=get_provider().name,
    )
    db.add(transaction)
    db.commit()
    db.refresh(transaction)

    try:
        result = get_provider().charge(
            payer,
            amount_cents=transaction.amount_cents,
            currency=transaction.currency,
            idempotency_key=f"txn-{transaction.id}",
        )
    except PaymentError as exc:
        transaction.status = TransactionStatus.FAILED.value
        transaction.failure_reason = str(exc)
        db.commit()
        raise HTTPException(
            status.HTTP_402_PAYMENT_REQUIRED, {"code": exc.code, "message": str(exc)}
        ) from exc

    transaction.status = (
        TransactionStatus.SUCCEEDED.value
        if result.status == "succeeded"
        else TransactionStatus.FAILED.value
    )
    transaction.provider_payment_id = result.payment_id
    transaction.failure_reason = result.failure_reason
    db.commit()
    db.refresh(transaction)

    if transaction.status == TransactionStatus.FAILED.value:
        raise HTTPException(
            status.HTTP_402_PAYMENT_REQUIRED,
            {
                "code": "CHARGE_DECLINED",
                "message": result.failure_reason or "The card was declined.",
                "transaction_id": transaction.id,
            },
        )

    return ChargeOut(
        transaction_id=transaction.id,
        status=transaction.status,
        amount_cents=transaction.amount_cents,
        currency=transaction.currency,
        modality=modality,
        similarity=match.similarity,
        payer=IdentifiedUser(
            id=payer.id, full_name=payer.full_name, has_payment_method=True
        ),
        seller_id=seller.id,
        card=CardOut(brand=payer.card_brand, last4=payer.card_last4),
        provider_payment_id=transaction.provider_payment_id,
        created_at=transaction.created_at,
    )


@router.get("/history", response_model=list[TransactionOut])
def history(
    role: str = Query(default="all", pattern="^(all|payer|seller)$"),
    current: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[TransactionOut]:
    """Transactions where the caller was the payer, the seller, or either."""
    query = db.query(Transaction)
    if role == "payer":
        query = query.filter(Transaction.payer_user_id == current.id)
    elif role == "seller":
        query = query.filter(Transaction.seller_user_id == current.id)
    else:
        query = query.filter(
            (Transaction.payer_user_id == current.id)
            | (Transaction.seller_user_id == current.id)
        )

    rows = query.order_by(Transaction.created_at.desc()).limit(200).all()
    out: list[TransactionOut] = []
    for t in rows:
        as_payer = t.payer_user_id == current.id
        counterparty = t.seller if as_payer else t.payer
        out.append(
            TransactionOut(
                id=t.id,
                role="payer" if as_payer else "seller",
                counterparty_name=counterparty.full_name if counterparty else "-",
                amount_cents=t.amount_cents,
                currency=t.currency,
                modality_used=t.modality_used,
                status=t.status,
                created_at=t.created_at,
            )
        )
    return out
