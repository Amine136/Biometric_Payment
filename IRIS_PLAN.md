# Iris — status and improvement route

## MEASURED 2026-08-01: THE MODEL DOES NOT DISCRIMINATE ON THIS CAMERA

Nine genuine pairs (same eye, separate captures across ~1.5 h) against twelve impostor pairs (left
eye vs right eye of the same person — phenotypically independent, so a valid impostor pair), all
through the shipped ROI pipeline:

| | n | min | median | max |
|---|---|---|---|---|
| genuine (same eye) | 9 | +0.6124 | +0.7286 | +0.8092 |
| impostor (left vs right) | 12 | +0.5456 | **+0.7517** | **+0.8586** |

**The impostor median is higher than the genuine median, and the impostor maximum is higher than
every genuine score.** ROC AUC = **0.426**, where 0.50 is a coin flip. The model is slightly worse
than chance at telling this person's left eye from their right eye.

| threshold | TAR | FAR |
|---|---|---|
| 0.60 | 100% | **83%** |
| 0.70 | 67% | 75% |
| 0.80 | 22% | 25% |
| 0.90 | 0% | 0% |

**No operating point exists.** There is no threshold at which this accepts genuine users and rejects
impostors, because the two distributions are the same distribution. Tuning `IRIS_MATCH_THRESHOLD` is
not a fix, and neither is a better cropper — the crop is already tight and correct.

The conclusion is about *this checkpoint on this camera*, not about iris biometrics: CASIA is
near-infrared at high iris resolution, this is a visible-light selfie camera on a dark brown iris,
and the domain gap is total. **Iris should go back to `IRIS_RECOGNIZER_BACKEND=demo`** (which fails
closed) unless an NIR capture device arrives. Steps 1–5 below remain accurate as a route, but step 1
has now been run in miniature and it returned a negative result.

Palm is unaffected and remains the working, calibrated modality.

---

## Prior status (superseded by the measurement above)

### ARMED WITH LOCALISATION (2026-07-31), UNCALIBRATED

`IRIS_RECOGNIZER_BACKEND=torch`, model version
`iris-resnet50-arcface-d512-grey-roi:iris_arcface_resnet50_best.pth` — ResNet50 + ArcFace trained on
CASIA, architecture and preprocessing matching the training author's reference script, now behind
the localisation and quality gates in `app/services/iris_roi.py` (steps 2 and 3 below, done).

**Still uncalibrated.** `IRIS_MATCH_THRESHOLD=0.60` has no measured basis, and every gate threshold
in `config.py` was set from two captures of one eye in one session. Step 1 is what fixes that, and
it is the remaining blocker. Treat iris as a demo, not as payment authentication.

Revert with `IRIS_RECOGNIZER_BACKEND=demo` at any time.

### The fail-open behaviour this replaced

Before localisation, the model embedded the whole 720x1280 selfie, in which the iris disc is ~1% of
the pixels. Ablation on the two stored captures:

| pair A/B, full frame | before (no ROI) | after (ROI) |
|---|---|---|
| iris present | +0.6564 ← server said MATCHED | +0.7403 |
| iris disc blacked out | +0.6573 (*higher*) | **REJECTED** `not_an_iris` |
| whole eye blacked out | +0.6061 (above threshold) | **REJECTED** `no_iris_found` |

Each image was 0.94–0.97 self-similar with its own iris removed: the iris contributed essentially
nothing, and a photo of the enrolled person with no eye in it authenticated as them. That is now
rejected rather than embedded. **The ablation result is solid and is what the ROI step fixed.**

> **CONTESTED — the "iris present" row is probably not a genuine pair.** Captures A and B appear to
> be *opposite* eyes of the same person (in A the nose sits left of the eye, in B right of it),
> pending the owner's confirmation. Left and right irises are phenotypically independent — texture
> forms stochastically, not genetically — so left-vs-right is a legitimate *impostor* pair, and a
> harder one than two strangers because skin, lashes, lighting, camera and session are all shared.
> If that reading is right, **+0.7403 is a false accept**, not an improvement, and there are **zero
> same-eye pairs on file**. Do not cite it as a genuine score.
>
> Augmentations of one disc (rotate ±5°, scale 95%, brightness ×1.1) score 0.90–0.99, but they share
> every pixel and are an upper bound, not a re-capture. They show the model is stable under small
> transforms and nothing more.
>
> The cheap discriminating test, ahead of the full step-1 dataset: **two captures of the same eye,
> taken separately with a small reposition.** If same-eye similarity does not clearly exceed 0.74,
> no usable threshold exists on this camera and iris cannot be authentication here.

Unrelated palm photos are likewise rejected (`no_iris_found` / `not_an_iris`) instead of being
silently embedded and scored against the gallery.

**Any iris template enrolled before this** is a full-frame vector and is not comparable with a disc
vector. The `-roi` suffix in the model version exists so that stays visible; `reset_modality` was run
and everyone must re-enrol.

**Palm is unaffected** and remains the calibrated, trustworthy modality: threshold 0.372, the
model's measured FAR 1% / TAR 98.5% point, with real ROI extraction and quality gates.

## What the training notes confirm

`~/Documents/Deploying the Model Exact.txt`, from whoever trained the checkpoint:

> The CASIA dataset contains tightly cropped images of irises. If you take a picture with your
> phone, you MUST crop the image around the iris first (either manually, or using an object
> detection model like YOLO). If you feed a full face or full eye, the model will output random
> noise.

Three things follow:

- **"full face _or full eye_"** — cropping to the eye is explicitly not enough. The 92 px iris disc
  found by Hough is the right granularity. Easy to under-crop here.
- **"random noise" is optimistic.** Noise would score near zero and fail *closed*. The ablation
  above shows what actually happens: confident, structured matching on the wrong signal, which
  clears threshold. That is the more dangerous failure.
- This also reconciles two impostor numbers that looked contradictory: 0.206 (iris vs *palm* photos,
  different scenes) and the recorded 0.688 (a pool of scene-similar pairs). Scene matching explains
  both.

Pipeline conformance: our one deviation from the reference is `convert("L")` before `convert("RGB")`
in `torch_recognizer.embed()`. The reference assumes CASIA-like input, where that line is a provable
no-op; it exists to normalise colour phone photos into the R=G=B form training saw, and it was
measured to help. Leave it.

## What was measured on a hand-cropped disc

Two stored captures of one eye, 68 s apart, embedded directly through `TorchRecognizer`:

- Tight 92 px iris disc, genuine pair: **+0.707**
- Uncropped, genuine pair: +0.656 — but per the ablation this measures scene, not iris, so it is
  not a biometric number at all.

So the cropped 0.707 is the only candidate signal. Caveats: **n=1 pair**, best case (same room,
same light, one minute apart), and the impostor side — one person's iris vs a *different person's*
iris — has never been tested. One identity is on file.

Capture quality: iris disc 92 px diameter, Laplacian variance 20 (palm captures reach 36), dark
brown iris under visible light.

## Improvement route

1. **Calibration dataset — the gate, and it is not code.** 5+ people x 5+ captures x 2 sessions in
   different lighting. Everything below is unverifiable without it. Feed it to
   `python -m scripts.iris_diagnostics --dir <one dir per eye>`, which prints FAR/TAR.
2. **~~Iris localisation~~ — DONE.** `app/services/iris_roi.py`: centre-constrained
   `cv2.HoughCircles`, candidates re-ranked by how much darker the disc is than its surrounding
   annulus (Hough ranks by roundness, which favours specular highlights and nostrils), cropped tight
   to the disc at 1.05x radius.

   MediaPipe was evaluated and rejected: 1.0 removed the `solutions` API entirely (no `face_mesh`),
   and its Tasks replacement needs a downloaded `.task` asset plus numpy 2.5 against this project's
   2.2. YOLO — the training author's suggestion — needs a trained iris detector, i.e. another
   dataset, so it is the heavier option rather than the default. `locate_iris` is the seam: swap the
   detector inside it and nothing else moves.

   The detector's radius window covers what the **capture guide coaches**, not just what the samples
   showed. `_GuidePainter` draws its inner ring at 0.28 x 0.55 = 0.154 of frame width, so a
   compliant capture has a radius near 110 px at 720 wide; an earlier 0.130 ceiling would have left
   exactly that undetected. `capture_camera.dart` already records this mistake being made once for
   palm, where the guide coached the framing its own gate rejected.

   Known limit: validated on n=2, one person, one distance, one session. Step 1 is what tests it.
3. **~~Quality gate~~ — DONE.** Five gates, each raising `CaptureRejected` with a reason the app maps
   to specific guidance: `no_iris_found`, `not_an_iris` (disc not darker than its surroundings),
   `iris_too_small` (the security gate — a small disc has no texture, so its embedding is dominated
   by whatever else is in frame), `iris_clipped`, `out_of_focus`. A failed localisation rejects and
   never falls back to the full frame. Covered by `tests/test_iris_roi.py`, which needs no
   checkpoint.
4. **Set `IRIS_MATCH_THRESHOLD` from step 1's sweep.** The current 0.60 has never had a measured
   basis. If genuine scores drift below it in real use, there may be no safe operating point on this
   camera at all — that is what the dataset reveals.
5. **Re-cut over:** `scripts/reset_modality.py --modality iris`, then re-enrol everyone (512-d torch
   vectors are incomparable with anything stored earlier).

## Permanent caveat

CASIA is near-infrared; this camera is not. Melanin is far more opaque in visible light, so brown
irises carry less usable texture. Expect worse-than-CASIA results regardless of how good the crop
gets. An NIR camera is the only thing that removes this.
