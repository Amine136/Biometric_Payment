"""Does the iris model separate people? And is the input cropped tightly enough for it to try?

The iris recognizer has no quality gate, unlike palm, whose vendored ROI step both crops and
rejects. It resizes whatever it is handed to 224x224 and embeds it. So nothing in the request path
will tell you that a capture was a whole face, or a whole eye with lids and brow -- the model
returns a confident, well-formed, unit-norm 512-d vector either way. This script is the only way to
find out.

    python -m scripts.iris_diagnostics --dir path/to/images           # one pool: impostor spread
    python -m scripts.iris_diagnostics --dir a --dir b --dir c        # one dir per person
    python -m scripts.iris_diagnostics --enrolled                     # the live gallery in the DB

With one directory per person it reports the two distributions that decide whether a threshold is
safe: intra-person (does someone agree with themselves?) and inter-person (does anyone match someone
else?). It then sweeps candidate thresholds and prints the observed FAR/TAR, which is the measurement
IRIS_MATCH_THRESHOLD's comment in config.py keeps pointing at and which nothing has yet supplied.

## RECORDED MEASUREMENT, 2026-07-30 -- why iris ships on the `demo` backend

Run over 21 uncropped captures that happened to be on this machine (19 palm photos and 2 full-eye
phone photos -- deliberately *no two of the same iris*), so all 210 pairs are impostor pairs and
every similarity should have been near zero:

    min -0.019   median +0.688   mean +0.636   max +1.000
    >= 0.372 (palm's point)  190/210  90.5%
    >= 0.60  (iris default)  147/210  70.0%
    >= 0.90                    7/210   3.3%

That is not degradation, it is collapse: fed input from outside its training distribution the model
maps unrelated images into one tight cone, so a stranger's photo matches anyone's enrolment. The
important consequence is that **no threshold repairs this** -- 0.90 still admits 3% -- so it cannot
be tuned away, and the shape of the failure (false ACCEPTS in a 1:N payment matcher) is the dangerous
direction. Only cropping to the iris disc fixes it, exactly as the model's integration notes warn.

Re-run this on real cropped irises before setting a threshold or arming the torch backend. If the
impostor median does not drop to near zero, the crop is still wrong.

A separate risk this script cannot measure: CASIA is near-infrared and phone cameras are not. Iris
texture images differently under NIR, so even a perfect crop from a phone is a domain shift.

## FOLLOW-UP, 2026-07-30 -- the collapse was half colour, and that half is now fixed

The measurement above was taken through the reference pipeline's bare `convert("RGB")`, which
preserves chroma. CASIA is near-infrared, so training never saw a non-grey tensor, and colour input
turns out to account for much of the collapse blamed on cropping. `torch_recognizer.embed()` now
reduces to one channel first (provably a no-op on single-channel input); every number this script
prints inherits that.

Re-measured on three tightly cropped irises from three *different* people (`sampels/`), which is 3
independent impostor pairs:

                              colour              greyscale
    P1 grey-green vs P2       +0.8099             +0.4433
    P1 grey-green vs P3       +0.8789             +0.3167
    P2 blue-grey  vs P3       +0.8200             +0.2666

    worst impostor incl. augmentations            +0.5304
    weakest augmentation self-similarity          +0.7710   (worst case: zoom +-15%)

So the model does discriminate, given R=G=B input AND a tight crop; neither alone suffices. The
phone captures behave sanely through the same path too -- against these three strangers they fell
from +0.709..+0.833 to +0.049..+0.298.

Three limits on that result, all of which still block arming the backend:

  1. **Three identities is three impostor pairs.** Enough to show the model is not broken; nowhere
     near enough to set a threshold. IRIS_MATCH_THRESHOLD remains unmeasured.
  2. **The "genuine" side is not genuine.** Those are augmentations of single photographs -- rotation,
     zoom, shift, gamma -- so they share every pixel and measure augmentation-invariance, an upper
     bound. A real second capture of the same eye will score lower, possibly much lower. The +0.24
     gap is optimistic by an unknown amount.
  3. **Stock photos, one visibly watermarked** across the iris, which can only inflate its pairs.

Scale remains a real constraint independent of all of the above: the iris spans ~48-55 px in the
phone captures against 150-250 px in CASIA, and zoom was the augmentation the embedding tolerated
worst.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.config import settings  # noqa: E402

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SWEEP = (0.372, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)


def describe(name: str, values: np.ndarray) -> None:
    if values.size == 0:
        print(f"  {name}: no pairs")
        return
    print(
        f"  {name}: n={values.size:5d}  min={values.min():+.3f}  median={np.median(values):+.3f}  "
        f"mean={values.mean():+.3f}  max={values.max():+.3f}"
    )


def embed_dir(recognizer, directory: Path) -> tuple[list[str], np.ndarray]:
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in SUFFIXES)
    if not paths:
        raise SystemExit(f"no images in {directory}")
    vectors, names = [], []
    for path in paths:
        try:
            vectors.append(recognizer.embed(path.read_bytes()))
            names.append(path.name)
        except Exception as exc:  # noqa: BLE001 -- report and continue, one bad file is not fatal
            print(f"  ! {path.name}: {type(exc).__name__}: {exc}")
    return names, np.vstack(vectors)


def load_enrolled(recognizer) -> dict[str, np.ndarray]:
    """Group the live iris gallery by user, so the DB can be measured without any files."""
    from app.database import SessionLocal
    from app.models import BiometricTemplate, User

    db = SessionLocal()
    try:
        rows = (
            db.query(BiometricTemplate, User)
            .join(User, User.id == BiometricTemplate.user_id)
            .filter(
                BiometricTemplate.modality == "iris",
                BiometricTemplate.is_active.is_(True),
            )
            .all()
        )
        if not rows:
            raise SystemExit("no active iris enrolments in the database")
        stale = {t.dim for t, _ in rows} - {recognizer.dim}
        if stale:
            raise SystemExit(
                f"stored iris templates have dim {sorted(stale)} but the active recognizer produces "
                f"{recognizer.dim}; those vectors came from a different model and are not comparable"
            )
        groups: dict[str, list[np.ndarray]] = {}
        for template, user in rows:
            vector = np.frombuffer(template.vector, dtype=np.float32)
            groups.setdefault(f"{user.full_name} (#{user.id})", []).append(vector)
        return {k: np.vstack(v) for k, v in groups.items()}
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--dir",
        action="append",
        type=Path,
        default=[],
        metavar="DIR",
        help="a directory of images. Repeat it once per person to get intra/inter numbers; "
        "give it once and every pair is treated as an impostor pair.",
    )
    parser.add_argument(
        "--enrolled",
        action="store_true",
        help="measure the active iris templates in the database instead of image files",
    )
    args = parser.parse_args()

    if not args.dir and not args.enrolled:
        parser.error("give at least one --dir, or --enrolled")

    # Built directly rather than through get_recognizer(), so the diagnostic works while the seam is
    # pointed at `demo`. Measuring the placeholder would be meaningless.
    from app.services.torch_recognizer import TorchRecognizer

    recognizer = TorchRecognizer(
        modality="iris",
        checkpoint=settings.iris_model_path,
        device=settings.torch_device,
    )
    print(f"model: {recognizer.model_version}  dim={recognizer.dim}")
    print(
        f"active iris backend: {settings.backend_for('iris')}   "
        f"IRIS_MATCH_THRESHOLD={settings.iris_match_threshold}\n"
    )

    if args.enrolled:
        groups = load_enrolled(recognizer)
    else:
        groups = {}
        for directory in args.dir:
            names, vectors = embed_dir(recognizer, directory)
            print(f"{directory}: {len(names)} image(s) embedded")
            groups[directory.name] = vectors

    single_pool = len(groups) == 1 and not args.enrolled

    intra: list[float] = []
    for label, vectors in groups.items():
        if len(vectors) < 2:
            continue
        scores = vectors @ vectors.T
        pairs = scores[np.triu_indices(len(vectors), k=1)]
        if not single_pool:
            describe(f"intra {label}", pairs)
        intra.extend(pairs.tolist())

    inter: list[float] = []
    for (_, a), (_, b) in itertools.combinations(groups.items(), 2):
        inter.extend((a @ b.T).reshape(-1).tolist())

    print()
    if single_pool:
        # One pool of images that are not the same iris: every pair is an impostor pair, and this is
        # the run that produced the recorded 2026-07-30 measurement above.
        impostor = np.asarray(intra, dtype=np.float64)
        print("ONE POOL -- treating every pair as an impostor pair")
        describe("impostor", impostor)
        genuine = np.asarray([], dtype=np.float64)
    else:
        genuine = np.asarray(intra, dtype=np.float64)
        impostor = np.asarray(inter, dtype=np.float64)
        describe("GENUINE  (same person) ", genuine)
        describe("IMPOSTOR (different)   ", impostor)

    print("\n  threshold      FAR (impostors accepted)      TAR (genuine accepted)")
    for t in SWEEP:
        far = float((impostor >= t).mean()) if impostor.size else float("nan")
        tar = float((genuine >= t).mean()) if genuine.size else float("nan")
        far_txt = f"{100 * far:6.1f}%  ({int((impostor >= t).sum()):d}/{impostor.size})"
        tar_txt = "n/a" if not genuine.size else f"{100 * tar:6.1f}%  ({int((genuine >= t).sum()):d}/{genuine.size})"
        flag = "  <-- current" if abs(t - settings.iris_match_threshold) < 1e-9 else ""
        print(f"  {t:<13.3f}  {far_txt:<28}  {tar_txt}{flag}")

    if impostor.size and float(np.median(impostor)) > 0.3:
        print(
            "\n  ** The impostor median is far above zero. Unrelated images are being mapped close\n"
            "     together, which is what happens when the input is not cropped to the iris disc.\n"
            "     Fix the crop -- do NOT try to compensate with a higher threshold."
        )


if __name__ == "__main__":
    main()
