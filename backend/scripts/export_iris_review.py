"""Export every stored iris capture as a browsable local gallery.

Writes `<data_dir>/iris_review/` -- an `index.html` plus a downscaled copy of each full frame and
the exact ROI crop the model was fed. Open the HTML in any browser; it needs no server and no
network.

Deliberately written into `backend/data/`, which is gitignored. These are photographs of a person's
face and eye -- biometric data -- and they should not land in the repository or on any hosted page.
Everything here stays on this machine.

Files are named `s<session>_<user>_<eye>_<template id>_<iris diameter>px` so the directory is
readable on its own, without the HTML.

    python -m scripts.export_iris_review
"""

from __future__ import annotations

import argparse
import html
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from scripts.iris_pair_eval import (
    EYE_OF_USER,
    ISO_GOOD_DIAMETER,
    ISO_MIN_DIAMETER,
    assign_sessions,
    load_captures,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
FULL_WIDTH = 520  # browsable, not original size -- a 2448 px frame is ~2 MB apiece


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", type=Path, default=BACKEND_DIR / "data" / "app.db")
    p.add_argument("--data-dir", type=Path, default=BACKEND_DIR / "data")
    p.add_argument("--out", type=Path, default=None, help="default: <data-dir>/iris_review")
    p.add_argument("--session-gap", type=float, default=60.0)
    return p.parse_args()


def crop_for(capture: dict) -> tuple[Image.Image | None, dict]:
    """Run the shipped localiser, returning (crop or None, info)."""
    from app.config import settings
    from app.services.iris_roi import locate_iris
    from app.services.recognition import CaptureRejected

    params = {
        "search_frac": settings.iris_search_frac,
        "min_radius_frac": settings.iris_min_radius_frac,
        "max_radius_frac": settings.iris_max_radius_frac,
        "min_radius_px": settings.iris_min_radius_px,
        "max_darkness_ratio": settings.iris_max_darkness_ratio,
        "min_focus": settings.iris_min_focus,
    }
    try:
        return locate_iris(capture["path"].read_bytes(), **params)
    except CaptureRejected as exc:
        return None, {"rejected": exc.reason, **exc.info}


def iso_verdict(diameter: float | None) -> tuple[str, str]:
    if diameter is None:
        return "-", "bad"
    if diameter >= ISO_GOOD_DIAMETER:
        return f"{diameter:.0f} px — meets the 200 px recommendation", "good"
    if diameter >= ISO_MIN_DIAMETER:
        return f"{diameter:.0f} px — over the 100 px floor, under the 200 px recommendation", "ok"
    return f"{diameter:.0f} px — BELOW the 100 px ISO floor", "bad"


PAGE_CSS = """
:root { color-scheme: light dark; }
body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 24px;
       background: Canvas; color: CanvasText; }
h1 { font-size: 20px; margin: 0 0 4px; }
p.sub { margin: 0 0 24px; opacity: .7; }
h2 { font-size: 16px; margin: 32px 0 12px; padding-bottom: 6px;
     border-bottom: 1px solid color-mix(in srgb, CanvasText 20%, transparent); }
.grid { display: grid; gap: 18px; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); }
.card { border: 1px solid color-mix(in srgb, CanvasText 18%, transparent);
        border-radius: 10px; overflow: hidden; }
.imgs { display: flex; gap: 0; align-items: flex-start;
        background: color-mix(in srgb, CanvasText 6%, transparent); }
.imgs img.full { width: 62%; display: block; }
.imgs img.crop { width: 38%; display: block; align-self: center; padding: 8px;
                 box-sizing: border-box; image-rendering: auto; }
.meta { padding: 10px 12px; font-size: 13px; }
.meta b { font-weight: 600; }
.tag { display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11.5px;
       margin-left: 6px; }
.good { background: #1a7f371f; color: #1a7f37; }
.ok   { background: #9a6d001f; color: #9a6d00; }
.bad  { background: #c0273c1f; color: #c0273c; }
@media (prefers-color-scheme: dark) {
  .good { color: #4ac26b; } .ok { color: #d4a72c; } .bad { color: #ff7b82; }
}
.row { display: flex; justify-content: space-between; gap: 8px; }
.row span:last-child { opacity: .75; }
"""


def main() -> None:
    args = parse_args()
    out = args.out or (args.data_dir / "iris_review")
    if out.exists():
        shutil.rmtree(out)
    (out / "full").mkdir(parents=True)
    (out / "crop").mkdir(parents=True)

    captures = load_captures(args.db, args.data_dir, EYE_OF_USER)
    if not captures:
        raise SystemExit("No iris captures found.")
    assign_sessions(captures, args.session_gap)
    captures.sort(key=lambda c: (c["session"], c["user_id"], c["id"]))

    cards: dict[int, list[str]] = {}
    for capture in captures:
        crop, info = crop_for(capture)
        diameter = float(info["diameter_px"]) if "diameter_px" in info else None
        stem = (f"s{capture['session']}_{capture['name']}_{capture['eye']}"
                f"_{capture['id']:03d}_{int(diameter) if diameter else 0}px")

        frame = ImageOps.exif_transpose(Image.open(capture["path"]))
        frame.thumbnail((FULL_WIDTH, FULL_WIDTH * 3))
        frame.convert("RGB").save(out / "full" / f"{stem}.jpg", quality=88)
        if crop is not None:
            crop.convert("RGB").save(out / "crop" / f"{stem}.jpg", quality=95)

        label, css = iso_verdict(diameter)
        status = info.get("rejected", "accepted")
        crop_img = (f'<img class="crop" src="crop/{stem}.jpg" alt="iris crop">'
                    if crop is not None else "")
        cards.setdefault(capture["session"], []).append(f"""
      <div class="card">
        <div class="imgs"><img class="full" src="full/{stem}.jpg" alt="full frame">{crop_img}</div>
        <div class="meta">
          <div class="row"><span><b>#{capture['id']} {html.escape(capture['name'])}</b>
            — {capture['eye']} eye</span><span>{capture['created']:%m-%d %H:%M}</span></div>
          <div class="row"><span>iris</span><span>{html.escape(label)}
            <span class="tag {css}">{css.upper()}</span></span></div>
          <div class="row"><span>frame width</span><span>{capture['frame_w']} px</span></div>
          <div class="row"><span>focus</span><span>{info.get('focus', '—')}</span></div>
          <div class="row"><span>status</span><span>{html.escape(status)}</span></div>
        </div>
      </div>""")

    sections = []
    for session in sorted(cards):
        block = [c for c in captures if c["session"] == session]
        when = min(c["created"] for c in block)
        width = block[0]["frame_w"]
        sections.append(
            f'<h2>Session {session} — {when:%Y-%m-%d %H:%M} — {len(block)} captures '
            f'at {width} px wide</h2>\n    <div class="grid">{"".join(cards[session])}</div>'
        )

    (out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>Iris captures</title>"
        f"<style>{PAGE_CSS}</style>"
        "<h1>Iris captures</h1>"
        "<p class=sub>Left image is the frame as captured; right is the exact crop the model was "
        "fed. Iris diameter is measured in the frame's own pixels, against ISO/IEC 19794-6 "
        "(100 px floor, 200 px recommended).</p>\n    "
        + "\n    ".join(sections),
        encoding="utf-8",
    )
    print(f"wrote {out}/index.html  ({len(captures)} captures)")
    print(f"open with:  xdg-open {out}/index.html")


if __name__ == "__main__":
    main()
