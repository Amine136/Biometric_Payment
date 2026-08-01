"""Rebuild FAISS indexes from the database.

Run this whenever the indexes and the database can have drifted apart:
  * after switching RECOGNIZER_BACKEND (stub vectors are not comparable with real-model vectors)
  * after changing EMBEDDING_DIM
  * if an index file was lost or corrupted

    python -m scripts.rebuild_indexes            # rebuild from stored vectors
    python -m scripts.rebuild_indexes --re-embed # re-run the recognizer on the stored images

`--re-embed` is the one to use after a model change: the stored vectors themselves are stale, so
the saved enrolment images must be pushed through the new model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.database import SessionLocal, create_all  # noqa: E402
from app.models import BiometricTemplate  # noqa: E402
from app.services import faiss_index  # noqa: E402
from app.services.recognition import (  # noqa: E402
    CaptureRejected,
    RecognitionError,
    get_recognizer,
)


def re_embed(db) -> tuple[int, int]:
    """Re-run the active recognizer over stored enrolment images. Returns (updated, retired).

    A stored image can legitimately fail the new model's quality gates -- the real palm model
    rejects captures the old placeholder happily embedded. Such a template is *retired*, not left
    holding a stale vector from another model: an un-comparable vector in the index is worse than
    an absent one. The whole run must not die on the first rejection either, or a single bad image
    blocks the migration.
    """
    updated = retired = 0
    for template in db.query(BiometricTemplate).filter(BiometricTemplate.is_active.is_(True)):
        if not template.image_path:
            print(f"  ! template {template.id} has no stored image -> retiring")
            template.is_active = False
            retired += 1
            continue
        path = settings.data_dir / template.image_path
        if not path.exists():
            print(f"  ! missing image {path} -> retiring template {template.id}")
            template.is_active = False
            retired += 1
            continue
        recognizer = get_recognizer(template.modality)
        try:
            vector = recognizer.embed(path.read_bytes())
        except CaptureRejected as exc:
            print(f"  ! template {template.id} ({template.modality}) rejected: {exc.reason} -> retiring")
            template.is_active = False
            retired += 1
            continue
        except RecognitionError as exc:
            print(f"  ! template {template.id} ({template.modality}) unreadable: {exc} -> retiring")
            template.is_active = False
            retired += 1
            continue
        template.vector = vector.tobytes()
        template.dim = int(vector.size)
        template.model_version = recognizer.model_version
        updated += 1
    db.commit()
    return updated, retired


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--re-embed", action="store_true", help="re-run the model on stored images")
    args = parser.parse_args()

    settings.ensure_dirs()
    create_all()
    db = SessionLocal()
    try:
        for modality in ("iris", "palm"):
            recognizer = get_recognizer(modality)
            print(
                f"{modality}: backend={settings.backend_for(modality)} "
                f"dim={recognizer.dim} model={recognizer.model_version}"
            )
        if args.re_embed:
            updated, retired = re_embed(db)
            print(f"re-embedded {updated} template(s), retired {retired}")
        for modality in ("iris", "palm"):
            faiss_index.reset(modality)
            (settings.index_dir / f"{modality}.index").unlink(missing_ok=True)
            count = faiss_index.rebuild_index(db, modality)
            print(f"  {modality}: {count} vector(s) indexed")
    finally:
        db.close()


if __name__ == "__main__":
    main()
