"""Merchant Risk Agent - Merchant Website Safety & Phishing Verification.

Analyzes URL features, DNS, WHOIS domain age, HTTPS connectivity, VirusTotal API,
Tavily reputation search, and ML classification model to produce a merchant risk report.
"""

from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from app.config import settings

logger = logging.getLogger(__name__)

_MERCHANT_MODEL = None
_MERCHANT_MODEL_LOADED = False

MODEL_COLUMNS = [
    'Index', 'UsingIP', 'LongURL', 'ShortURL', 'Symbol@', 'Redirecting//', 'PrefixSuffix-',
    'SubDomains', 'HTTPS', 'DomainRegLen', 'Favicon', 'NonStdPort', 'HTTPSDomainURL',
    'RequestURL', 'AnchorURL', 'LinksInScriptTags', 'ServerFormHandler', 'InfoEmail',
    'AbnormalURL', 'WebsiteForwarding', 'StatusBarCust', 'DisableRightClick',
    'UsingPopupWindow', 'IframeRedirection', 'AgeofDomain', 'DNSRecording',
    'WebsiteTraffic', 'PageRank', 'GoogleIndex', 'LinksPointingToPage', 'StatsReport'
]


def _load_merchant_model() -> Any:
    global _MERCHANT_MODEL, _MERCHANT_MODEL_LOADED
    if _MERCHANT_MODEL_LOADED:
        return _MERCHANT_MODEL

    model_path = settings.agents_models_dir / "merchant_risk_model.pkl"
    if model_path.exists():
        try:
            import joblib
            _MERCHANT_MODEL = joblib.load(model_path)
            logger.info("Loaded Merchant Risk ML model from %s", model_path)
        except Exception as exc:
            logger.warning("Failed loading Merchant Risk ML model: %s", exc)
    else:
        logger.info("Merchant Risk model not found at %s. Using heuristic risk engine.", model_path)

    _MERCHANT_MODEL_LOADED = True
    return _MERCHANT_MODEL


def dns_check(domain: str) -> int:
    try:
        import dns.resolver
        dns.resolver.resolve(domain, "A")
        return 1
    except Exception:
        return -1


def domain_age_check(domain: str) -> int:
    try:
        import whois
        info = whois.whois(domain)
        creation = info.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        if creation and isinstance(creation, datetime):
            age_days = (datetime.now() - creation).days
            return 1 if age_days > 365 else -1
        return -1
    except Exception:
        return -1


def https_check(url: str) -> int:
    try:
        resp = requests.get(url, timeout=5)
        return 1 if resp.status_code < 400 else -1
    except Exception:
        return -1


def virustotal_check(url: str) -> dict[str, Any]:
    api_key = settings.virustotal_api_key or os.getenv("VIRUSTOTAL_API_KEY", "")
    if not api_key:
        return {"malicious": 0, "status": "No VirusTotal API Key"}

    endpoint = "https://www.virustotal.com/api/v3/urls"
    headers = {"x-apikey": api_key}
    try:
        resp = requests.post(endpoint, headers=headers, data={"url": url}, timeout=5)
        if resp.status_code != 200:
            return {"malicious": 0, "status": f"VirusTotal Error {resp.status_code}"}
        scan_id = resp.json()["data"]["id"]
        report = requests.get(f"https://www.virustotal.com/api/v3/analyses/{scan_id}", headers=headers, timeout=5)
        return report.json()["data"]["attributes"]["stats"]
    except Exception as exc:
        logger.warning("VirusTotal check error: %s", exc)
        return {"malicious": 0, "error": str(exc)}


def tavily_reputation(url: str) -> str:
    api_key = settings.tavily_api_key or os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return "No Tavily API key configured for merchant reputation search."

    try:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=api_key)
        results = tavily.search(query=f"Is website safe {url} scam phishing review", max_results=5)
        return "\n".join([r.get("content", "") for r in results.get("results", [])])
    except Exception as exc:
        return f"Tavily search error: {exc}"


def extract_url_features(url: str) -> Any:
    parsed = urlparse(url)
    features = {col: 0 for col in MODEL_COLUMNS}
    features["Index"] = 0
    features["UsingIP"] = 1 if parsed.netloc.replace(".", "").isdigit() else -1
    features["LongURL"] = 1 if len(url) > 75 else -1
    features["Symbol@"] = 1 if "@" in url else -1
    features["Redirecting//"] = 1 if "//" in url[7:] else -1
    features["PrefixSuffix-"] = -1 if "-" in parsed.netloc else 1
    features["HTTPS"] = 1 if parsed.scheme == "https" else -1

    try:
        import pandas as pd
        return pd.DataFrame([features])
    except ImportError:
        return features


def merchant_prediction(url: str) -> dict[str, Any]:
    features_data = extract_url_features(url)

    model = _load_merchant_model()
    if model is not None:
        try:
            import pandas as pd
            if not isinstance(features_data, pd.DataFrame):
                df = pd.DataFrame([features_data])
            else:
                df = features_data
            df = df[MODEL_COLUMNS]

            pred = int(model.predict(df)[0])
            prob = float(model.predict_proba(df)[0][1])
            return {
                "prediction": "Phishing" if pred == 1 else "Legitimate",
                "class": pred,
                "phishing_probability": prob,
            }
        except Exception as exc:
            logger.warning("Merchant Risk ML model inference failed: %s", exc)

    # Heuristic Fallback
    parsed = urlparse(url)
    score = 0.1
    if parsed.scheme != "https":
        score += 0.3
    if len(url) > 75:
        score += 0.2
    if "-" in parsed.netloc or "@" in url:
        score += 0.3

    pred = 1 if score >= 0.5 else 0
    return {
        "prediction": "Phishing" if pred == 1 else "Legitimate",
        "class": pred,
        "phishing_probability": min(score, 0.99),
    }


def run_merchant_risk_agent(url: str) -> dict[str, Any]:
    ai_result = merchant_prediction(url)
    reputation = tavily_reputation(url)
    vt = virustotal_check(url)

    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        report_text = f"Merchant AI evaluation for {url}:\nPrediction: {ai_result['prediction']}\nProbability: {ai_result['phishing_probability']:.1%}"
    else:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = f"""
You are a professional Merchant Risk Evaluation Agent.
Analyze whether the merchant website is safe before initiating payment.

Website URL: {url}
AI Phishing Prediction: {ai_result}
VirusTotal Stats: {vt}
Web Reputation: {reputation}

Provide:
1. Merchant Risk Score (0-100)
2. Risk Level: (LOW / MEDIUM / HIGH)
3. Technical Explanation
4. Final Security Recommendation
"""
            res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)



            report_text = res.text
        except Exception as exc:
            report_text = f"Merchant report synthesis error: {exc}"

    return {
        "url": url,
        "prediction": ai_result,
        "virustotal": vt,
        "report": report_text,
    }
