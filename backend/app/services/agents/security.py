"""Security Agent - Payment Transaction Fraud Risk Evaluation.

Detects suspicious payment transactions using XGBoost model or heuristic fallback,
retrieves latest security context via Tavily, and synthesizes expert explanation via Gemini.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

_MODEL = None
_PREPROCESSOR = None
_MODELS_LOADED = False


def _load_ml_model() -> tuple[Any, Any]:
    global _MODEL, _PREPROCESSOR, _MODELS_LOADED
    if _MODELS_LOADED:
        return _MODEL, _PREPROCESSOR

    models_dir: Path = settings.agents_models_dir
    model_path = models_dir / "security_model.pkl"
    preprocessor_path = models_dir / "preprocessor.pkl"

    if model_path.exists() and preprocessor_path.exists():
        try:
            import joblib
            import sklearn.compose._column_transformer
            if not hasattr(sklearn.compose._column_transformer, '_RemainderColsList'):
                class _RemainderColsList(list):
                    pass
                setattr(sklearn.compose._column_transformer, '_RemainderColsList', _RemainderColsList)

            _MODEL = joblib.load(model_path)
            _PREPROCESSOR = joblib.load(preprocessor_path)

            logger.info("Security Agent ML model & preprocessor loaded successfully from %s", models_dir)
        except Exception as exc:
            logger.warning("Failed loading Security ML model from %s: %s. Using heuristic fallback.", models_dir, exc)
    else:
        logger.info("Security ML model pickle files not found at %s. Using heuristic risk engine.", models_dir)

    _MODELS_LOADED = True
    return _MODEL, _PREPROCESSOR


def prepare_transaction(
    step: float,
    transaction_type: str,
    amount: float,
    oldbalanceOrg: float,
    newbalanceOrig: float,
    oldbalanceDest: float,
    newbalanceDest: float,
) -> Any:
    data = {
        "step": float(step),
        "type": str(transaction_type),
        "amount": float(amount),
        "oldbalanceOrg": float(oldbalanceOrg),
        "newbalanceOrig": float(newbalanceOrig),
        "oldbalanceDest": float(oldbalanceDest),
        "newbalanceDest": float(newbalanceDest),
        "isFlaggedFraud": float(0),
    }

    try:
        import pandas as pd
        return pd.DataFrame([data])
    except ImportError:
        return data


def predict_transaction(transaction_data: Any) -> tuple[int, float]:
    model, preprocessor = _load_ml_model()

    if model is not None and preprocessor is not None:
        try:
            import pandas as pd
            if not isinstance(transaction_data, pd.DataFrame):
                transaction_data = pd.DataFrame([transaction_data])
            transformed = preprocessor.transform(transaction_data)
            prob = float(model.predict_proba(transformed)[0][1])
            pred = int(prob >= 0.5)
            return pred, prob
        except Exception as exc:
            logger.warning("Security ML inference failed: %s. Falling back to heuristic rules.", exc)

    # Extract fields from DataFrame or dict
    if hasattr(transaction_data, "iloc"):
        row = transaction_data.iloc[0].to_dict()
    elif isinstance(transaction_data, list):
        row = transaction_data[0]
    else:
        row = transaction_data

    amount = float(row.get("amount", 0))
    old_orig = float(row.get("oldbalanceOrg", 0))
    new_orig = float(row.get("newbalanceOrig", 0))
    tx_type = str(row.get("type", "")).upper()

    score = 0.1
    if amount > 200_000:
        score += 0.4
    if old_orig > 0 and (old_orig - amount != new_orig) and abs(old_orig - amount - new_orig) > 1.0:
        score += 0.3
    if tx_type in ("TRANSFER", "CASH_OUT") and amount > 50_000:
        score += 0.2

    prob = min(score, 0.99)
    pred = int(prob >= 0.5)
    return pred, prob


def get_web_security_context(query: str) -> str:
    api_key = settings.tavily_api_key or os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return "No Tavily API key configured for live threat intelligence search."

    try:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=api_key)
        res = tavily.search(query=query, max_results=3)
        return "\n".join([r.get("content", "") for r in res.get("results", [])])
    except Exception as exc:
        logger.warning("Tavily search failed: %s", exc)
        return f"Unable to fetch live threat intel: {exc}"


def ask_llm(prompt: str) -> str:
    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return "Gemini API key is not configured. Set GEMINI_API_KEY in environment or .env."

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)



        return res.text
    except Exception as exc:
        logger.error("Gemini API call failed: %s", exc)
        return f"Security AI synthesis unavailable: {exc}"


def run_security_agent(
    step: float = 1,
    transaction_type: str = "TRANSFER",
    amount: float = 1000.0,
    oldbalanceOrg: float = 5000.0,
    newbalanceOrig: float = 4000.0,
    oldbalanceDest: float = 0.0,
    newbalanceDest: float = 1000.0,
) -> dict[str, Any]:
    tx_data = prepare_transaction(
        step, transaction_type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest
    )
    prediction, probability = predict_transaction(tx_data)

    context = get_web_security_context("Latest online payment fraud trends banking cybersecurity")

    dict_repr = tx_data.to_dict(orient="records")[0] if hasattr(tx_data, "to_dict") else tx_data

    prompt = f"""
You are a cybersecurity expert specialized in payment systems.

Fraud probability from AI model: {probability:.2%}
Prediction outcome: {"Fraud / High Risk" if prediction else "Legitimate / Safe"}

Latest Security Threat Intelligence Context:
{context}

Transaction Parameters:
{dict_repr}

Provide a concise analysis explaining:
1. Risk assessment reasoning
2. Possible fraud indicators detected
3. Actionable security recommendations for transaction approval
"""
    explanation = ask_llm(prompt)

    return {
        "prediction": prediction,
        "fraud_probability": probability,
        "llm_response": explanation,
    }
