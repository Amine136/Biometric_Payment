"""Is the palm enrolment any good? Answers the three questions from context.md §12.

The quality gates cannot tell you this. A capture that segmented a chair leg instead of a hand
passes every gate with a plausible radius and background fraction, and yields a perfectly confident
embedding -- of the chair. The only ways to catch it are to look at the crop and to check whether
the numbers separate people. This script does both.

    python -m scripts.palm_diagnostics                 # numbers only
    python -m scripts.palm_diagnostics --crops out.png # + render every crop beside its original
    python -m scripts.palm_diagnostics --modality iris

Three checks, and all three matter -- any one alone will mislead you:

  1. WHERE THE ROI LANDED. roi.py hunts for the palm between 42% and 96% of the hand's length below
     the fingertips. A palm centre sits around 0.45-0.60 of the hand span. Higher means it found the
     forearm, and the "palm" crop is really a wrist crease.
  2. INTRA-GALLERY similarity -- does a person agree with themselves? Necessary but NOT sufficient:
     cropping the same wrong region five times scores beautifully against itself.
  3. INTER-PERSON similarity -- the one that matters for safety. While the worst impostor pair sits
     above the match threshold, false accepts are possible no matter how good everything else looks.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.models import BiometricTemplate, User  # noqa: E402

OK, BAD = "ok", "**"


def load_roi():
    """Import the vendored roi.py by path (it is not a package)."""
    roi_path = settings.palm_package_dir / "roi.py"
    if not roi_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("roi_diag", roi_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def circle_position(roi, cv2, path: str) -> tuple[float, float, float] | None:
    """Where the inscribed circle landed: (fraction of hand span, radius, span/width aspect).

    Delegates to palm_shape_metrics(), which is what the recognizer's own gates call. The numbers
    printed here are therefore literally the numbers the gates test, and the two cannot drift apart.
    """
    from app.services.palm_arcface_recognizer import palm_shape_metrics

    full = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if full is None:
        return None
    h, w = full.shape
    scale = roi.SMALL_W / w
    small = cv2.resize(full, (roi.SMALL_W, int(h * scale)), interpolation=cv2.INTER_AREA)

    shape = palm_shape_metrics(roi, small)
    if shape is None:
        return None
    return shape["position"], shape["radius"], shape["aspect"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", default="palm", choices=["palm", "iris"])
    parser.add_argument("--crops", metavar="PNG", help="render every crop beside its original")
    args = parser.parse_args()

    threshold = settings.match_threshold(args.modality)
    db = SessionLocal()
    try:
        rows = (
            db.query(BiometricTemplate, User.full_name)
            .join(User, User.id == BiometricTemplate.user_id)
            .filter(
                BiometricTemplate.modality == args.modality,
                BiometricTemplate.is_active.is_(True),
            )
            .order_by(BiometricTemplate.user_id, BiometricTemplate.id)
            .all()
        )
    finally:
        db.close()

    if not rows:
        print(f"no active {args.modality} enrolments")
        return

    galleries: dict[tuple[int, str], list[tuple[int, np.ndarray, str | None]]] = {}
    for template, name in rows:
        galleries.setdefault((template.user_id, name), []).append(
            (template.id, np.frombuffer(template.vector, dtype=np.float32), template.image_path)
        )

    print(f"{args.modality}: {len(rows)} active template(s), threshold {threshold}")

    # --- 1. where the ROI landed ---------------------------------------------------
    roi = load_roi() if args.modality == "palm" else None
    if roi is not None:
        try:
            import cv2
        except ImportError:
            cv2 = None
        if cv2 is not None:
            print(
                f"\n=== 1. where the ROI landed (0.0=fingertips, 1.0=wrist; palm sits 0.45-0.60,"
                f" gate rejects above {settings.palm_max_palm_pos}) ==="
            )
            print(f"  {'tmpl':>5s} {'user':>18s} {'at':>6s} {'radius':>7s} {'aspect':>6s}  verdict")
            for (uid, name), items in galleries.items():
                for tid, _, image_path in items:
                    if not image_path:
                        continue
                    full_path = settings.data_dir / image_path
                    if not full_path.exists():
                        print(f"  {tid:>5d} {name:>18s} {'-':>6s} {'-':>7s} {'-':>6s}  image missing")
                        continue
                    result = circle_position(roi, cv2, str(full_path))
                    if result is None:
                        print(f"  {tid:>5d} {name:>18s} {'-':>6s} {'-':>7s} {'-':>6s}  no hand found")
                        continue
                    at, radius, aspect = result
                    # Same ceiling the recognizer's forearm_not_palm gate applies, read from
                    # settings so tuning PALM_MAX_PALM_POS cannot make this column disagree with
                    # what the app would actually accept.
                    verdict = (
                        OK if at <= settings.palm_max_palm_pos else f"{BAD} FOREARM, not palm"
                    )
                    print(f"  {tid:>5d} {name:>18s} {at:>6.2f} {radius:>7.1f} {aspect:>6.2f}  {verdict}")

    # --- 2. intra-gallery ----------------------------------------------------------
    print("\n=== 2. intra-gallery: does a person agree with themselves? ===")
    print("  (necessary but NOT sufficient -- the same wrong crop five times also scores well)")
    for (uid, name), items in galleries.items():
        if len(items) < 2:
            print(f"  user={uid} {name:18s} n=1  (single capture, nothing to compare)")
            continue
        sims = [float(a[1] @ b[1]) for a, b in itertools.combinations(items, 2)]
        median = float(np.median(sims))
        verdict = OK if median > 0.6 else f"{BAD} LOW (want >0.6)"
        print(
            f"  user={uid} {name:18s} n={len(items)} "
            f"min={min(sims):+.3f} median={median:+.3f} max={max(sims):+.3f}  {verdict}"
        )

    # --- 3. inter-person: the safety-critical one ----------------------------------
    print("\n=== 3. inter-person: THE ONE THAT MATTERS FOR SAFETY ===")
    worst = -1.0
    worst_pair = None
    if len(galleries) < 2:
        print("  only one person enrolled -- enrol a second to measure separation at all")
    else:
        for a, b in itertools.combinations(list(galleries), 2):
            sims = [float(x[1] @ y[1]) for x in galleries[a] for y in galleries[b]]
            top = max(sims)
            if top > worst:
                worst, worst_pair = top, (a[1], b[1])
            verdict = OK if top < threshold else f"{BAD} EXCEEDS THRESHOLD {threshold}"
            print(
                f"  {a[1]:>16s} vs {b[1]:<16s} median={float(np.median(sims)):+.3f} "
                f"max={top:+.3f}  {verdict}"
            )

    print("\n=== verdict ===")
    if worst_pair is None:
        print("  inconclusive: need at least two enrolled people")
    elif worst >= threshold:
        print(
            f"  FAIL: {worst_pair[0]} and {worst_pair[1]} score {worst:.3f} against each other, "
            f"at or above the {threshold} accept threshold."
        )
        print("  Two different people are confusable, so a match means little. False accepts are")
        print("  possible regardless of how good anything else looks. Fix capture technique and")
        print("  re-enrol -- see context.md section 12.")
    else:
        margin = threshold - worst
        print(
            f"  PASS on separation: worst impostor pair {worst:.3f}, "
            f"{margin:.3f} below the {threshold} threshold."
        )
        print("  Check section 1 and 2 above are also clean, and look at the crops (--crops).")

    if args.crops:
        render_crops(galleries, args.crops)


def render_crops(galleries, out_path: str) -> None:
    """Original beside what the model actually received. The fastest way to spot a bad segmentation."""
    roi = load_roi()
    if roi is None:
        print("\n(no palm package vendored; cannot render crops)")
        return
    try:
        import cv2
    except ImportError:
        print("\n(opencv not installed; cannot render crops)")
        return

    size = 180
    tiles = []
    for (uid, name), items in galleries.items():
        for tid, _, image_path in items:
            if not image_path:
                continue
            path = settings.data_dir / image_path
            if not path.exists():
                continue
            full = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if full is None:
                continue
            result = roi.palm_roi(str(path))
            crop = (
                cv2.resize(result[0], (size, size))
                if result is not None
                else np.zeros((size, size), np.uint8)
            )
            width = int(full.shape[1] * size / full.shape[0])
            thumb = cv2.resize(full, (width, size))
            label = np.zeros((size, 92), np.uint8)
            cv2.putText(label, f"{name[:10]}", (3, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)
            cv2.putText(label, f"#{tid}", (3, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)
            tiles.append(np.hstack([label, thumb, np.full((size, 4), 90, np.uint8), crop]))

    if not tiles:
        print("\n(no stored images to render)")
        return
    widest = max(t.shape[1] for t in tiles)
    padded = [
        np.vstack(
            [
                np.hstack([t, np.full((size, widest - t.shape[1]), 30, np.uint8)]),
                np.full((6, widest), 30, np.uint8),
            ]
        )
        for t in tiles
    ]
    cv2.imwrite(out_path, np.vstack(padded))
    print(f"\nwrote {out_path} ({len(tiles)} crops) -- left: what the camera saw, right: what the "
          f"model got.\nIf the right-hand image is not a palm with visible lines, that template is "
          f"noise.")


if __name__ == "__main__":
    main()
