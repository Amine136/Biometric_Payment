"""Authentication: the app-access gate.

Being logged in never determines who gets charged -- see routes/payment.py.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.schemas import CardOut, LoginRequest, MeOut, RegisterRequest, TokenOut, UserOut
from app.security import create_access_token, get_current_user, hash_password, verify_password
from app.services.enrollment import active_template
from app.services.payments import get_provider

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenOut:
    existing = db.query(User).filter(User.email == payload.email.lower()).one_or_none()
    if existing is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")

    user = User(
        full_name=payload.full_name.strip(),
        email=payload.email.lower(),
        phone=payload.phone,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.flush()

    # Create the payment-provider customer up front so card capture during enrolment is one call.
    try:
        user.stripe_customer_id = get_provider().ensure_customer(user)
    except Exception:  # noqa: BLE001 - provider outage must not block account creation
        user.stripe_customer_id = None

    db.commit()
    db.refresh(user)
    return TokenOut(access_token=create_access_token(user.id), user=UserOut.model_validate(user))


@router.post("/login", response_model=TokenOut)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenOut:
    user = db.query(User).filter(User.email == payload.email.lower()).one_or_none()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    return TokenOut(access_token=create_access_token(user.id), user=UserOut.model_validate(user))


@router.get("/me", response_model=MeOut)
def me(current: User = Depends(get_current_user), db: Session = Depends(get_db)) -> MeOut:
    return MeOut(
        **UserOut.model_validate(current).model_dump(),
        has_payment_method=current.has_payment_method,
        card=CardOut(brand=current.card_brand, last4=current.card_last4),
        enrolled={
            modality: active_template(db, current.id, modality) is not None
            for modality in ("iris", "palm")
        },
    )
