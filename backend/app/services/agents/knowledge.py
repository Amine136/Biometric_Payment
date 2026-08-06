"""Payment Knowledge Agent - Hybrid RAG & Payment Domain Assistant.

Answers payment, banking, and settlement questions using local FAISS vector search,
Tavily live web search, and Gemini LLM.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

_FAISS_DB = None
_FAISS_LOADED = False


def _get_vector_db() -> Any:
    global _FAISS_DB, _FAISS_LOADED
    if _FAISS_LOADED:
        return _FAISS_DB

    faiss_path = settings.agents_faiss_dir
    docs_path = settings.agents_knowledge_dir

    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS

        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        if faiss_path.exists() and (faiss_path / "index.faiss").exists():
            _FAISS_DB = FAISS.load_local(str(faiss_path), embedding_model, allow_dangerous_deserialization=True)
            logger.info("Loaded FAISS database from %s", faiss_path)
        elif docs_path.exists():
            from langchain_community.document_loaders import TextLoader
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            documents = []
            for root, _, files in os.walk(str(docs_path)):
                for f in files:
                    if f.endswith(".txt"):
                        loader = TextLoader(os.path.join(root, f), encoding="utf-8")
                        documents.extend(loader.load())

            if documents:
                splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
                chunks = splitter.split_documents(documents)
                _FAISS_DB = FAISS.from_documents(chunks, embedding_model)
                faiss_path.mkdir(parents=True, exist_ok=True)
                _FAISS_DB.save_local(str(faiss_path))
                logger.info("Created and saved FAISS database at %s", faiss_path)
    except Exception as exc:
        logger.warning("FAISS vector DB initialization skipped/failed: %s", exc)

    _FAISS_LOADED = True
    return _FAISS_DB


def retrieve_local_knowledge(question: str, k: int = 4) -> str:
    db = _get_vector_db()
    if db is None:
        return ""
    try:
        docs = db.similarity_search(question, k=k)
        return "\n\n".join([d.page_content for d in docs])
    except Exception as exc:
        logger.warning("Local vector retrieval error: %s", exc)
        return ""


def retrieve_web_knowledge(question: str) -> str:
    api_key = settings.tavily_api_key or os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return ""
    try:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=api_key)
        res = tavily.search(query=question, max_results=3)
        return "\n\n".join([r.get("content", "") for r in res.get("results", [])])
    except Exception as exc:
        logger.warning("Tavily search error: %s", exc)
        return ""


def run_payment_knowledge_agent(question: str) -> str:
    local_ctx = retrieve_local_knowledge(question)
    web_ctx = retrieve_web_knowledge(question)

    context = f"LOCAL KNOWLEDGE:\n{local_ctx or 'N/A'}\n\nLATEST WEB INFORMATION:\n{web_ctx or 'N/A'}"

    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return f"Payment Assistant Answer for: '{question}'\n\nContext:\n{context}\n\n(Note: Set GEMINI_API_KEY for full AI synthesis)"

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = f"""
You are an expert payment and banking systems advisor.
Use the provided local knowledge and latest web information context to answer the user question professionally and concisely.

Context:
{context}

Question:
{question}
"""
        response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)



        return response.text
    except Exception as exc:
        logger.error("Gemini API call failed: %s", exc)
        return f"Payment assistant temporary error: {exc}"
