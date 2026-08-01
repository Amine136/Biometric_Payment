"""FAISS index wrapper, one index per modality.

Design rule: the index is a *cache*, never the source of truth. `biometric_templates` in the
database holds every vector, and `rebuild_index()` reconstructs an index from it. That is the
recovery path when an index file is lost, corrupted, or the embedding model changes dimension.

IndexIDMap2 over IndexFlatIP: vectors are L2-normalised by the recognizer, so inner product is
cosine similarity, and IDMap2 lets us store the template's own database id as the FAISS id, so a
search result maps straight back to a row without a side table.
"""

from __future__ import annotations

import threading
from pathlib import Path

import faiss
import numpy as np
from sqlalchemy.orm import Session

from app.config import settings

_locks: dict[str, threading.Lock] = {"iris": threading.Lock(), "palm": threading.Lock()}
_indexes: dict[str, faiss.Index] = {}


def _index_path(modality: str) -> Path:
    return settings.index_dir / f"{modality}.index"


def _new_index(dim: int) -> faiss.Index:
    return faiss.IndexIDMap2(faiss.IndexFlatIP(dim))


def _dim_for(modality: str) -> int:
    """The authoritative dimension for a modality: whatever its recognizer actually produces.

    Deliberately not `settings.embedding_dim`. That setting only governs the stub and demo
    backends; the real palm model's dimension comes from its own config.json. Reading the global
    here would build a 256-d index for a 512-d model.
    """
    from app.services.recognition import get_recognizer

    return get_recognizer(modality).dim


def get_index(modality: str, dim: int | None = None) -> faiss.Index:
    """Load the index from disk once, or create an empty one."""
    if modality in _indexes:
        return _indexes[modality]

    dim = dim or _dim_for(modality)
    path = _index_path(modality)
    if path.exists():
        index = faiss.read_index(str(path))
        if index.d != dim:
            # Dimension drift means the model changed: the on-disk index is stale, not usable.
            raise ValueError(
                f"{modality} index has dim {index.d} but the recognizer produces {dim}. "
                f"Delete {path} and call rebuild_index()."
            )
    else:
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        index = _new_index(dim)

    _indexes[modality] = index
    return index


def _persist(modality: str, index: faiss.Index) -> None:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(_index_path(modality)))


def add(modality: str, faiss_id: int, vector: np.ndarray) -> None:
    with _locks[modality]:
        index = get_index(modality, dim=vector.size)
        # Replacing an existing id is a re-enrolment; remove first so it cannot appear twice.
        index.remove_ids(np.array([faiss_id], dtype=np.int64))
        index.add_with_ids(vector.reshape(1, -1).astype(np.float32), np.array([faiss_id], dtype=np.int64))
        _persist(modality, index)


def remove(modality: str, faiss_id: int) -> None:
    with _locks[modality]:
        index = get_index(modality)
        index.remove_ids(np.array([faiss_id], dtype=np.int64))
        _persist(modality, index)


def search(modality: str, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return [(faiss_id, similarity)] best first, empty when the index holds nothing."""
    index = get_index(modality, dim=vector.size)
    if index.ntotal == 0:
        return []
    k = min(k, index.ntotal)
    scores, ids = index.search(vector.reshape(1, -1).astype(np.float32), k)
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]


def size(modality: str) -> int:
    return get_index(modality).ntotal


def rebuild_index(db: Session, modality: str) -> int:
    """Rebuild a modality's index from the database. Returns the number of vectors indexed."""
    from app.models import BiometricTemplate

    templates = (
        db.query(BiometricTemplate)
        .filter(BiometricTemplate.modality == modality, BiometricTemplate.is_active.is_(True))
        .all()
    )

    dim = _dim_for(modality)
    stale = [t.id for t in templates if t.dim != dim]
    if stale:
        raise ValueError(
            f"{modality}: template(s) {stale[:5]} were embedded at a different dimension than the "
            f"active recognizer produces ({dim}). Re-embed them (--re-embed) or delete them; "
            f"vectors from a different model are not comparable."
        )

    with _locks[modality]:
        index = _new_index(dim)
        if templates:
            vectors = np.vstack(
                [np.frombuffer(t.vector, dtype=np.float32).reshape(1, -1) for t in templates]
            )
            ids = np.array([t.faiss_id for t in templates], dtype=np.int64)
            index.add_with_ids(vectors, ids)
        _indexes[modality] = index
        _persist(modality, index)

    return len(templates)


def reset(modality: str | None = None) -> None:
    """Drop in-memory indexes (tests, and after a dimension change)."""
    if modality:
        _indexes.pop(modality, None)
    else:
        _indexes.clear()
