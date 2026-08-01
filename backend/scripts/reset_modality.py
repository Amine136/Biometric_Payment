"""Retire every enrolment for one modality and drop its index.

Use this when the stored templates cannot be salvaged, as opposed to `rebuild_indexes.py
--re-embed`, which re-runs the current model over the saved images and keeps whatever passes.

Re-embedding is the wrong tool after a *recognizer swap where the old captures were taken under
different capture rules*. The palm model's ROI step assumes a plain bright background; captures
made for the old placeholder were taken against dark, cluttered ones. On such an image the
segmentation latches onto the largest dark object instead of the hand and returns a perfectly
well-formed 512-d embedding of, say, a keyboard -- with a plausible radius and background fraction,
so no quality gate fires. Re-embedding would therefore fill the index with confident vectors of
furniture. Those are not templates of anybody, but they would be matched against.

Users re-enrol afterwards. Rows are retired rather than deleted, so the history stays inspectable.

    python -m scripts.reset_modality --modality palm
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", required=True, choices=["iris", "palm"])
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args()

    settings.ensure_dirs()
    create_all()
    db = SessionLocal()
    try:
        active = (
            db.query(BiometricTemplate)
            .filter(
                BiometricTemplate.modality == args.modality,
                BiometricTemplate.is_active.is_(True),
            )
            .all()
        )
        users = sorted({t.user_id for t in active})
        print(f"{args.modality}: {len(active)} active template(s) across user(s) {users}")
        if not active:
            print("nothing to do")
        elif not args.yes:
            reply = input(f"Retire all {len(active)} and delete the index? [y/N] ").strip().lower()
            if reply != "y":
                print("aborted")
                return

        for template in active:
            template.is_active = False
        db.commit()

        index_path = settings.index_dir / f"{args.modality}.index"
        faiss_index.reset(args.modality)
        index_path.unlink(missing_ok=True)
        print(f"retired {len(active)} template(s); deleted {index_path}")
        print(f"those users must re-enrol {args.modality} before they can pay with it")
    finally:
        db.close()


if __name__ == "__main__":
    main()
