"""Enrolment orchestration: image -> embedding -> template row -> FAISS.

Unlike identification, enrolment binds to the *authenticated* user. That asymmetry is the core of
the design: you enrol yourself, but the till identifies whoever it scans.

A user holds **several** active templates per modality, not one. The palmprint model is calibrated
for a gallery of five captures scored best-of-K, so one capture per person would be using it well
outside the conditions it was measured under. Multiple templates are also what makes the
per-user grouping in `identification.py` necessary -- see the note there.
"""

from __future__ import annotations

import datetime as dt
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.models import BiometricTemplate, User
from app.services import faiss_index
from app.services.recognition import CaptureRejected, get_recognizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RejectedCapture:
    """One capture that failed a quality gate, with the reason the app should act on."""

    index: int
    reason: str
    message: str
    info: dict = field(default_factory=dict)


class InsufficientCaptures(RuntimeError):
    """Too few captures passed the quality gates to form a usable gallery.

    Nothing is written when this is raised: a partial gallery would be worse than none, because it
    would silently lower the person's match rate at the till.
    """

    def __init__(self, usable: int, required: int, rejected: list[RejectedCapture]) -> None:
        super().__init__(
            f"Only {usable} of {usable + len(rejected)} captures were usable; {required} required."
        )
        self.usable = usable
        self.required = required
        self.rejected = rejected


def _store_image(modality: str, image_bytes: bytes, filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower() or ".jpg"
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{uuid.uuid4().hex[:8]}{suffix}"
    target = settings.upload_dir / modality / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(image_bytes)
    return str(target.relative_to(settings.data_dir))


def active_templates(db: Session, user_id: int, modality: str) -> list[BiometricTemplate]:
    """Every live capture in this user's gallery for the modality, newest first."""
    return (
        db.query(BiometricTemplate)
        .filter(
            BiometricTemplate.user_id == user_id,
            BiometricTemplate.modality == modality,
            BiometricTemplate.is_active.is_(True),
        )
        .order_by(BiometricTemplate.created_at.desc(), BiometricTemplate.id.desc())
        .all()
    )


def active_template(db: Session, user_id: int, modality: str) -> BiometricTemplate | None:
    """The most recent capture, for status display only.

    Deliberately `.first()` and not `.one_or_none()`: a gallery legitimately holds several active
    captures, so the single-row query this replaced would now raise MultipleResultsFound.
    """
    templates = active_templates(db, user_id, modality)
    return templates[0] if templates else None


def embed_image(modality: str, image_bytes: bytes) -> np.ndarray:
    return get_recognizer(modality).embed(image_bytes)


def enroll(
    db: Session,
    user: User,
    modality: str,
    captures: list[tuple[bytes, str | None]],
    min_usable: int | None = None,
) -> tuple[list[BiometricTemplate], list[RejectedCapture]]:
    """Enrol (or re-enrol) `user` for `modality` from one or more captures.

    Re-enrolling retires the whole previous gallery: mixing captures taken under two different
    model versions, or from two different hands, in one identity is how a gallery quietly stops
    meaning one person.

    Returns (created templates, rejected captures). Raises InsufficientCaptures -- writing
    nothing -- when too few captures pass the quality gates.
    """
    if not captures:
        raise InsufficientCaptures(0, min_usable or 1, [])

    recognizer = get_recognizer(modality)
    required = min_usable if min_usable is not None else settings.min_usable_captures(modality)

    # Embed everything *before* touching the database. A capture that fails a gate must not leave a
    # half-built gallery behind, and the gates are the cheap part.
    vectors: list[tuple[np.ndarray, bytes, str | None]] = []
    rejected: list[RejectedCapture] = []
    for position, (image_bytes, filename) in enumerate(captures):
        try:
            vectors.append((recognizer.embed(image_bytes), image_bytes, filename))
        except CaptureRejected as exc:
            # The measured geometry, not just the reason. Without it a run of rejections cannot be
            # told apart from a mis-tuned gate, which is exactly what happened on 2026-07-25.
            logger.info(
                "enroll(%s) user=%s capture %d rejected: %s %s",
                modality, user.id, position, exc.reason, exc.info,
            )
            rejected.append(RejectedCapture(position, exc.reason, exc.message, exc.info))

    if len(vectors) < required:
        raise InsufficientCaptures(len(vectors), required, rejected)

    for previous in active_templates(db, user.id, modality):
        previous.is_active = False
        faiss_index.remove(modality, previous.faiss_id)
    db.flush()

    templates: list[BiometricTemplate] = []
    for vector, image_bytes, filename in vectors:
        template = BiometricTemplate(
            user_id=user.id,
            modality=modality,
            vector=vector.tobytes(),
            dim=int(vector.size),
            faiss_id=0,  # replaced below; the row id is the faiss id
            image_path=_store_image(modality, image_bytes, filename),
            model_version=recognizer.model_version,
            is_active=True,
        )
        db.add(template)
        db.flush()  # assigns template.id
        template.faiss_id = template.id
        db.flush()
        templates.append(template)

    # Index last: if it throws, the transaction rolls back and we are not left with rows the
    # index does not know about.
    for template, (vector, _, _) in zip(templates, vectors, strict=True):
        faiss_index.add(modality, template.faiss_id, vector)
    db.commit()
    for template in templates:
        db.refresh(template)

    logger.info(
        "enroll(%s): user=%s gallery=%d rejected=%d model=%s",
        modality, user.id, len(templates), len(rejected), recognizer.model_version,
    )
    return templates, rejected


def revoke(db: Session, user: User, modality: str) -> bool:
    """Retire the user's entire gallery for the modality."""
    templates = active_templates(db, user.id, modality)
    if not templates:
        return False
    for template in templates:
        template.is_active = False
        faiss_index.remove(modality, template.faiss_id)
    db.commit()
    return True
