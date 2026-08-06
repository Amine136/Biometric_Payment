"""Genuine-vs-impostor evaluation for stored iris captures.

Answers one question: **does the iris model discriminate on this camera?** It ROI-crops every stored
iris capture through the shipped `locate_iris`, embeds each crop, and splits the pairwise cosine
similarities into same-eye (genuine) and different-eye (impostor) distributions, then reports ROC
AUC and TAR/FAR at a sweep of thresholds.

## Three things this script does deliberately differently from grouping by account

**1. It groups by EYE, not by user account.** The accounts encode which eye was photographed in
their names (`Left019`, `Rightproton`, `Rightprotonme`) but a name is not evidence. `Rightproton`
(user 2) and `Rightprotonme` (user 5) are the *same physical eye* on two accounts -- verified on the
full frames by nose position, which is stable under mirroring: in every user-2 and user-5 capture the
nose sits to the lower-right of the eye, and in every user-1 capture it sits to the lower-left. Group
those two accounts as one identity and 2-vs-5 is a genuine pair; group by account and it is scored as
an impostor pair, which silently poisons the impostor distribution with genuine matches.

`EYE_OF_USER` below is that mapping. It is a claim about the *photographs*, re-checkable by eye, and
`--eye` overrides it without editing the file.

**2. It partitions by capture session.** New captures land under the same `user_id` as old ones. If
the retake test re-shoots the same eyes at a larger iris diameter, mixing old and new captures inside
one genuine distribution measures a capture-resolution domain gap rather than the model. Sessions are
cut at any gap longer than `--session-gap` minutes, and within-session, cross-session and pooled
numbers are all reported separately. **The within-newest-session block is the answer to the retake
question**; the pooled number is not.

**3. It embeds with `roi=None` after cropping itself.** `locate_iris` runs once here, so the
recognizer must not run it again on an already-cropped disc -- a second pass would search for an iris
inside an iris. The crop is handed over as PNG bytes, which is lossless, so this is the same pipeline
the server runs and not an approximation of it.

## Reading the output

At these sample sizes the pairs are not independent (each image appears in many pairs), so the AUC
has wide error bars. AUC ~0.5 is chance. Treat anything below ~0.75 as "not shown to discriminate"
rather than as a measurement of how well it discriminates.

    python -m scripts.iris_pair_eval
    python -m scripts.iris_pair_eval --eye 1=left --eye 2=right --eye 5=right
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import itertools
import sqlite3
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent

# Which physical eye each account's captures show. NOT taken from the account names -- read off the
# full frames by nose position (see the module docstring), then confirmed by the owner on
# 2026-08-01: three accounts re-enrolled, two of the right eye and one of the left. Re-check with
# --eye if a different eye is ever enrolled on an existing account.
EYE_OF_USER = {1: "left", 2: "right", 5: "right"}

# ISO/IEC 19794-6 iris diameter: 100 px is the floor, 200 px the recommendation.
ISO_MIN_DIAMETER = 100
ISO_GOOD_DIAMETER = 200


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=BACKEND_DIR / "data" / "app.db")
    p.add_argument("--data-dir", type=Path, default=BACKEND_DIR / "data")
    p.add_argument(
        "--eye", action="append", default=[], metavar="USER_ID=EYE",
        help="Override the eye a user's captures show, e.g. --eye 5=eyeB. Repeatable.",
    )
    p.add_argument(
        "--session-gap", type=float, default=60.0,
        help="Minutes between captures that starts a new session (default 60).",
    )
    p.add_argument(
        "--thresholds", type=str, default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90",
    )
    return p.parse_args()


def load_captures(db_path: Path, data_dir: Path, eye_map: dict[int, str]) -> list[dict]:
    """Every stored iris capture, active or retired, with its user, eye and timestamp."""
    con = sqlite3.connect(db_path)
    rows = con.execute(
        "SELECT t.id, t.user_id, u.full_name, t.image_path, t.created_at, t.is_active "
        "FROM biometric_templates t JOIN users u ON u.id = t.user_id "
        "WHERE t.modality = 'iris' ORDER BY t.created_at, t.id"
    ).fetchall()
    con.close()

    captures = []
    for tid, uid, name, rel_path, created, active in rows:
        path = data_dir / rel_path
        if not path.exists():
            print(f"  ! template #{tid}: {rel_path} is missing from disk, skipped")
            continue
        if uid not in eye_map:
            print(f"  ! template #{tid}: user {uid} ({name}) has no eye assignment, skipped")
            continue
        # Frame width up front: assign_sessions cuts on it, so it cannot wait for the embed pass.
        # EXIF-transposed to match what locate_iris measures against.
        from PIL import Image, ImageOps

        with Image.open(path) as probe:
            frame_w = ImageOps.exif_transpose(probe).size[0]

        captures.append({
            "id": tid, "user_id": uid, "name": name, "path": path,
            "created": dt.datetime.fromisoformat(created), "eye": eye_map[uid],
            "active": bool(active), "frame_w": frame_w,
        })
    return captures


def assign_sessions(captures: list[dict], gap_minutes: float) -> None:
    """Label each capture with a session index.

    Cut on a time gap longer than `gap_minutes`, and *also* on any change of frame width. A
    resolution change is a capture-configuration change, and pooling two resolutions into one
    distribution measures the difference between them rather than the model -- which is the same
    trap the time-based split exists to avoid. On 2026-08-01 the 720 px and 2448 px sets were
    37 minutes apart and would otherwise have landed in one session.
    """
    session = 0
    previous: dt.datetime | None = None
    previous_width: int | None = None
    for capture in sorted(captures, key=lambda c: c["created"]):
        too_late = (
            previous is not None
            and (capture["created"] - previous).total_seconds() > gap_minutes * 60
        )
        rescaled = previous_width is not None and capture["frame_w"] != previous_width
        if too_late or rescaled:
            session += 1
        capture["session"] = session
        previous = capture["created"]
        previous_width = capture["frame_w"]


def crop_and_embed(captures: list[dict]) -> None:
    """ROI-crop through the shipped gates, then embed the crop. Records geometry or rejection."""
    from PIL import Image, ImageOps

    from app.config import settings
    from app.services.iris_roi import locate_iris
    from app.services.recognition import CaptureRejected
    from app.services.torch_recognizer import TorchRecognizer

    roi_params = {
        "search_frac": settings.iris_search_frac,
        "min_radius_frac": settings.iris_min_radius_frac,
        "max_radius_frac": settings.iris_max_radius_frac,
        "min_radius_px": settings.iris_min_radius_px,
        "max_darkness_ratio": settings.iris_max_darkness_ratio,
        "min_focus": settings.iris_min_focus,
    }
    # roi=None: locate_iris has already run below, and a second pass would hunt for an iris disc
    # inside an iris disc.
    recognizer = TorchRecognizer(
        modality="iris", checkpoint=settings.model_path("iris"),
        device=settings.torch_device, roi=None,
    )
    print(f"model: {recognizer.model_version}  (embedding the crop, roi=None)\n")

    for capture in captures:
        image_bytes = capture["path"].read_bytes()
        try:
            crop, info = locate_iris(image_bytes, **roi_params)
        except CaptureRejected as exc:
            capture["rejected"] = exc.reason
            capture["info"] = exc.info
            continue
        capture["info"] = info
        # True iris pixels in the frame as captured, not the working-space radius the gates use.
        capture["diameter"] = float(info["diameter_px"])
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")  # lossless: no second JPEG generation
        capture["vector"] = recognizer.embed(buffer.getvalue())


def report_captures(captures: list[dict]) -> None:
    print("=" * 86)
    print("CAPTURES")
    print("=" * 86)
    print(f"{'#':>4} {'user':<16} {'eye':<6} {'sess':>4} {'when':<17} {'frame':>6} {'iris px':>8} "
          f"{'ISO':<5} {'focus':>7}  status")
    for capture in sorted(captures, key=lambda c: (c["created"], c["id"])):
        info = capture.get("info", {})
        diameter = capture.get("diameter")
        if diameter is None:
            geometry, iso = "-", "-"
        else:
            geometry = f"{diameter:.0f}"
            iso = "OK" if diameter >= ISO_GOOD_DIAMETER else ("min" if diameter >= ISO_MIN_DIAMETER else "FAIL")
        status = capture.get("rejected", "ok")
        print(f"{capture['id']:>4} {capture['name']:<16} {capture['eye']:<6} {capture['session']:>4} "
              f"{capture['created'].strftime('%m-%d %H:%M:%S'):<17} {capture['frame_w']:>6} "
              f"{geometry:>8} {iso:<5} {str(info.get('focus', '-')):>7}  {status}")

    usable = [c for c in captures if "vector" in c]
    diameters = [c["diameter"] for c in usable]
    print(f"\n{len(usable)}/{len(captures)} captures usable.")
    if diameters:
        print(f"iris diameter: min {min(diameters):.0f} px, median {np.median(diameters):.0f} px, "
              f"max {max(diameters):.0f} px "
              f"(ISO/IEC 19794-6: >={ISO_MIN_DIAMETER} px required, {ISO_GOOD_DIAMETER} px recommended)")
    print()


def pairs_of(captures: list[dict]) -> tuple[list[tuple], list[tuple]]:
    """Split every unordered pair into (genuine = same eye, impostor = different eye)."""
    genuine, impostor = [], []
    for a, b in itertools.combinations(captures, 2):
        similarity = float(np.dot(a["vector"], b["vector"]))
        (genuine if a["eye"] == b["eye"] else impostor).append((similarity, a, b))
    return genuine, impostor


def auc(genuine: list[float], impostor: list[float]) -> float | None:
    """ROC AUC via the Mann-Whitney statistic: P(genuine > impostor), ties counting half."""
    if not genuine or not impostor:
        return None
    wins = sum(
        1.0 if g > i else 0.5 if g == i else 0.0
        for g in genuine for i in impostor
    )
    return wins / (len(genuine) * len(impostor))


def describe(label: str, scores: list[float]) -> None:
    if not scores:
        print(f"  {label:<24} n=0")
        return
    array = np.array(scores)
    print(f"  {label:<24} n={len(array):<4} min {array.min():+.4f}  median {np.median(array):+.4f}  "
          f"max {array.max():+.4f}  mean {array.mean():+.4f}")


def report_block(title: str, genuine: list[tuple], impostor: list[tuple], thresholds: list[float]) -> None:
    print("-" * 86)
    print(title)
    print("-" * 86)
    genuine_scores = [s for s, _, _ in genuine]
    impostor_scores = [s for s, _, _ in impostor]
    describe("genuine (same eye)", genuine_scores)
    describe("impostor (diff eye)", impostor_scores)

    area = auc(genuine_scores, impostor_scores)
    if area is None:
        print("\n  ROC AUC: not computable (one side is empty)\n")
        return
    verdict = (
        "DISCRIMINATES" if area >= 0.75
        else "not shown to discriminate" if area >= 0.60
        else "AT OR BELOW CHANCE"
    )
    print(f"\n  ROC AUC = {area:.3f}   ({verdict};  0.50 = coin flip)")

    print(f"\n  {'threshold':>10} {'TAR':>8} {'FAR':>8}")
    for threshold in thresholds:
        tar = sum(s >= threshold for s in genuine_scores) / len(genuine_scores)
        far = sum(s >= threshold for s in impostor_scores) / len(impostor_scores)
        print(f"  {threshold:>10.2f} {tar:>7.0%} {far:>7.0%}")

    if impostor_scores and genuine_scores:
        worst = max(impostor, key=lambda t: t[0])
        print(f"\n  highest impostor pair: {worst[0]:+.4f}  #{worst[1]['id']} ({worst[1]['eye']}) "
              f"vs #{worst[2]['id']} ({worst[2]['eye']})")
        best = min(genuine, key=lambda t: t[0])
        print(f"  lowest genuine pair:   {best[0]:+.4f}  #{best[1]['id']} ({best[1]['eye']}) "
              f"vs #{best[2]['id']} ({best[2]['eye']})")
    print()


def main() -> None:
    args = parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    eye_map = dict(EYE_OF_USER)
    for override in args.eye:
        user_id, _, eye = override.partition("=")
        eye_map[int(user_id)] = eye

    print("eye assignment (verified on the full frames, not from account names):")
    for user_id, eye in sorted(eye_map.items()):
        print(f"  user {user_id} -> {eye}")
    print()

    captures = load_captures(args.db, args.data_dir, eye_map)
    if not captures:
        raise SystemExit("No iris captures found.")
    assign_sessions(captures, args.session_gap)
    crop_and_embed(captures)
    report_captures(captures)

    usable = [c for c in captures if "vector" in c]
    if len(usable) < 2:
        raise SystemExit("Fewer than two captures survived the quality gates; nothing to pair.")

    sessions = sorted({c["session"] for c in usable})
    print("=" * 86)
    print("SIMILARITY DISTRIBUTIONS")
    print("=" * 86)
    print(f"sessions: {len(sessions)} (cut at gaps > {args.session_gap:.0f} min)\n")

    for session in sessions:
        block = [c for c in usable if c["session"] == session]
        when = min(c["created"] for c in block).strftime("%Y-%m-%d %H:%M")
        genuine, impostor = pairs_of(block)
        median = np.median([c["diameter"] for c in block])
        report_block(
            f"WITHIN SESSION {session}  ({when}, {len(block)} captures, median iris {median:.0f} px)",
            genuine, impostor, thresholds,
        )

    if len(sessions) > 1:
        genuine, impostor = pairs_of(usable)
        cross_genuine = [t for t in genuine if t[1]["session"] != t[2]["session"]]
        cross_impostor = [t for t in impostor if t[1]["session"] != t[2]["session"]]
        report_block("CROSS-SESSION ONLY (pairs spanning two sessions)",
                     cross_genuine, cross_impostor, thresholds)
        report_block("POOLED (all sessions together -- mixes capture qualities, read with care)",
                     genuine, impostor, thresholds)


if __name__ == "__main__":
    main()
