"""Comparison Agent - Payment Technology & Provider Benchmark Engine.

Extracts financial/payment entities from prompt, retrieves factual web context via Tavily,
and generates structured Markdown comparison tables, pros/cons, and recommendations.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


def extract_entities(question: str) -> list[str]:
    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return ["Payment Systems"]

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = f"""
Extract every payment-related technology, provider, or banking entity from the question.

Question: {question}

Return ONLY a valid JSON list of strings. Example: ["Visa", "Mastercard", "PayPal"]
"""
        res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)



        cleaned = res.text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(cleaned)
        if isinstance(parsed, list) and len(parsed) > 0:
            return [str(e) for e in parsed]
    except Exception as exc:
        logger.warning("Entity extraction failed: %s", exc)

    return ["Payment Technologies"]


def build_comparison_context(entities: list[str]) -> str:
    api_key = settings.tavily_api_key or os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return "No Tavily API key available for web comparison retrieval."

    context_str = ""
    try:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=api_key)
        for entity in entities:
            res = tavily.search(query=f"{entity} payment technology specifications", search_depth="advanced", max_results=3)
            context_str += f"\n===== {entity} =====\n"
            for r in res.get("results", []):
                context_str += r.get("content", "") + "\n"
    except Exception as exc:
        logger.warning("Tavily search for comparison error: %s", exc)

    return context_str


def run_comparison_agent(question: str) -> dict[str, Any]:
    entities = extract_entities(question)
    context = build_comparison_context(entities)

    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return {
            "entities": entities,
            "answer": f"# Comparison Request for: {question}\n\nEntities: {entities}\n\n*Set GEMINI_API_KEY in .env for full AI comparison table synthesis.*",
        }

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = f"""
You are a Payment Comparison Agent.
Your responsibilities:
1. Compare payment technologies, providers, protocols, or banking systems factually.
2. Produce structured comparison tables in Markdown.
3. Highlight pros, cons, and provide a professional recommendation.

User Question:
{question}

Retrieved Context:
{context}

Generate:
1. Professional Markdown comparison table
2. Key Advantages
3. Key Disadvantages
4. Final Recommendation

Return clean Markdown only.
"""
        response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)



        answer = response.text
    except Exception as exc:
        logger.error("Gemini API call failed for comparison: %s", exc)
        answer = f"Comparison Agent error: {exc}"

    return {
        "entities": entities,
        "answer": answer,
    }
