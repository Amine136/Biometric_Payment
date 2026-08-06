"""FastAPI Routes for AI Agents.

Completely decoupled endpoints under `/api/v1/agents` serving:
- `/chat`: Master Router AI Assistant endpoint.
- `/security-check`: Direct pre-flight transaction fraud analysis.
- `/merchant-check`: Merchant website phishing & reputation check.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, status

from app.services.agents.router import run_master_agent
from app.services.agents.security import run_security_agent
from app.services.agents.merchant import run_merchant_risk_agent

router = APIRouter(prefix="/agents", tags=["ai-agents"])


class ChatRequest(BaseModel):
    prompt: str = Field(..., description="User prompt or query for the AI assistant", example="Compare Visa vs Mastercard vs PayPal")
    params: Optional[dict[str, Any]] = Field(default=None, description="Optional payload parameters for transaction or merchant evaluation")


class SecurityCheckRequest(BaseModel):
    step: float = Field(default=1.0, description="Transaction step timestamp index")
    transaction_type: str = Field(default="TRANSFER", description="Type of transaction (e.g. TRANSFER, CASH_OUT)")
    amount: float = Field(..., gt=0, description="Transaction amount")
    oldbalanceOrg: float = Field(..., ge=0, description="Payer initial balance")
    newbalanceOrig: float = Field(..., ge=0, description="Payer balance after transaction")
    oldbalanceDest: float = Field(..., ge=0, description="Payee initial balance")
    newbalanceDest: float = Field(..., ge=0, description="Payee balance after transaction")


class MerchantCheckRequest(BaseModel):
    url: str = Field(..., description="Merchant website URL or domain name to verify", example="https://stripe.com")


@router.post("/chat")
def chat_agent(payload: ChatRequest) -> dict[str, Any]:
    """Master AI Assistant Chat Endpoint.

    Automatically routes intent to Payment Knowledge RAG, Payment Tech Comparison,
    Security Fraud Risk, or Merchant Phishing Risk agents.
    """
    if not payload.prompt.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Prompt string cannot be empty.",
        )
    return run_master_agent(payload.prompt, payload.params)


@router.post("/security-check")
def security_check(payload: SecurityCheckRequest) -> dict[str, Any]:
    """Pre-flight Transaction Fraud Risk Check Endpoint."""
    return run_security_agent(
        step=payload.step,
        transaction_type=payload.transaction_type,
        amount=payload.amount,
        oldbalanceOrg=payload.oldbalanceOrg,
        newbalanceOrig=payload.newbalanceOrig,
        oldbalanceDest=payload.oldbalanceDest,
        newbalanceDest=payload.newbalanceDest,
    )


@router.post("/merchant-check")
def merchant_check(payload: MerchantCheckRequest) -> dict[str, Any]:
    """Merchant Website & URL Phishing Safety Verification Endpoint."""
    if not payload.url.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="URL parameter cannot be empty.",
        )
    return run_merchant_risk_agent(payload.url)
