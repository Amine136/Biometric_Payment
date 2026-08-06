"""Master Router Agent - Intent Routing & Execution Orchestrator.

Analyzes incoming user queries, classifies intent (SECURITY, MERCHANT_RISK, COMPARISON, PAYMENT_KNOWLEDGE),
and dispatches execution to the corresponding sub-agent.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from app.config import settings
from app.services.agents.comparison import run_comparison_agent
from app.services.agents.knowledge import run_payment_knowledge_agent
from app.services.agents.merchant import run_merchant_risk_agent
from app.services.agents.security import run_security_agent

logger = logging.getLogger(__name__)

ROUTER_PROMPT = """
You are the Master Intent Classifier for a Biometric & AI Financial Payment Platform.

Classify the user message into exactly ONE of the following routing categories:
- SECURITY: User is asking to check transaction safety or fraud risk.
- MERCHANT_RISK: User provides a website URL or domain name to analyze for phishing/scam.
- COMPARISON: User is asking to compare two or more payment methods, gateways, protocols, or technologies (e.g., vs, compare).
- PAYMENT_KNOWLEDGE: General payment, settlement, ISO 20022, or banking system questions.

Return ONLY the category string (e.g., SECURITY, MERCHANT_RISK, COMPARISON, PAYMENT_KNOWLEDGE).
"""


def route_request(user_message: str) -> str:
    msg_lower = user_message.lower().strip()

    # Rule-based fast routing overrides
    if "http://" in msg_lower or "https://" in msg_lower or "www." in msg_lower or ".com" in msg_lower:
        return "MERCHANT_RISK"
    if "vs" in msg_lower or "compare" in msg_lower or "difference between" in msg_lower:
        return "COMPARISON"
    if "fraud" in msg_lower or "suspicious" in msg_lower or "transaction risk" in msg_lower:
        return "SECURITY"

    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return "PAYMENT_KNOWLEDGE"

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = f"{ROUTER_PROMPT}\nUser Message: {user_message}"
        res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)



        category = res.text.strip().upper()
        if category in ("SECURITY", "MERCHANT_RISK", "COMPARISON", "PAYMENT_KNOWLEDGE"):
            return category
    except Exception as exc:
        logger.warning("LLM intent routing failed: %s. Defaulting to PAYMENT_KNOWLEDGE.", exc)

    return "PAYMENT_KNOWLEDGE"


def run_master_agent(user_message: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    params = params or {}
    intent = route_request(user_message)
    logger.info("Master Router classified intent as: %s for prompt: %r", intent, user_message[:50])

    if intent == "MERCHANT_RISK":
        url = params.get("url") or user_message
        for word in user_message.split():
            if word.startswith("http://") or word.startswith("https://") or word.startswith("www."):
                url = word
                break
        res = run_merchant_risk_agent(url)
        return {"intent": "MERCHANT_RISK", "response": res}

    elif intent == "SECURITY":
        res = run_security_agent(
            step=params.get("step", 1),
            transaction_type=params.get("transaction_type", "TRANSFER"),
            amount=params.get("amount", 1000.0),
            oldbalanceOrg=params.get("oldbalanceOrg", 5000.0),
            newbalanceOrig=params.get("newbalanceOrig", 4000.0),
            oldbalanceDest=params.get("oldbalanceDest", 0.0),
            newbalanceDest=params.get("newbalanceDest", 1000.0),
        )
        return {"intent": "SECURITY", "response": res}

    elif intent == "COMPARISON":
        res = run_comparison_agent(user_message)
        return {"intent": "COMPARISON", "response": res}

    else:
        answer = run_payment_knowledge_agent(user_message)
        return {"intent": "PAYMENT_KNOWLEDGE", "response": {"answer": answer}}
