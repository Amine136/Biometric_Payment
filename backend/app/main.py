"""FastAPI entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import create_all
from app.routes import agents, auth, iris, palm, payment

from app.services import faiss_index
from app.services.recognition import get_recognizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    create_all()
    # Load recognizers and indexes once, not per request.
    for modality in ("iris", "palm"):
        recognizer = get_recognizer(modality)
        faiss_index.get_index(modality, dim=recognizer.dim)
        logger.info(
            "%s ready: backend=%s model=%s dim=%d threshold=%.3f margin=%.3f indexed=%d",
            modality,
            settings.backend_for(modality),
            recognizer.model_version,
            recognizer.dim,
            settings.match_threshold(modality),
            settings.match_margin_for(modality),
            faiss_index.size(modality),
        )
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for module in (agents, auth, iris, palm, payment):
    app.include_router(module.router, prefix=settings.api_prefix)


@app.get("/health", tags=["meta"])
def health() -> dict:
    """The fastest diagnostic. Reports per modality, because the two are on different backends."""
    modalities = {}
    for modality in ("iris", "palm"):
        recognizer = get_recognizer(modality)
        modalities[modality] = {
            "backend": settings.backend_for(modality),
            "model_version": recognizer.model_version,
            "dim": recognizer.dim,
            "threshold": settings.match_threshold(modality),
            "margin": settings.match_margin_for(modality),
            "enroll_captures": settings.enroll_captures(modality),
            "min_usable_captures": settings.min_usable_captures(modality),
            "indexed": faiss_index.size(modality),
        }
    return {
        "status": "ok",
        # Kept for the app's provider check and any existing client.
        "recognizer_backend": settings.recognizer_backend,
        "payment_provider": settings.payment_provider,
        "embedding_dim": settings.embedding_dim,
        "indexed": {m: modalities[m]["indexed"] for m in modalities},
        "modalities": modalities,
    }
