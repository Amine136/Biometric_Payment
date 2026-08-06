# Iris — status and improvement route

## 2026-08-01, THE TORCH: NO MEASURABLE IMPROVEMENT (AUC 0.675 clean, 0.723 all-15)

Session 4, 15 captures on the **rear camera with the LED torch on** (templates 16–30, 22:28–22:31
UTC), same three accounts, same 2448 px frames, same median iris diameter as session 3. The torch
is visible in the crops as a small round specular dot on the pupil, replacing the large rectangular
screen reflection that dominated session 3.

| | session 3 (rear, no torch) | session 4 (rear + torch) |
|---|---|---|
| median iris | 476 px | 476 px |
| genuine median | +0.6317 | +0.7147 |
| impostor median | +0.4585 | +0.6321 |
| impostor max | **+0.6099** (below genuine median) | **+0.8104** (above genuine median) |
| **AUC, clean crops** | **0.812** | **0.675** |
| AUC, all 15 | 0.809 | 0.723 |
| AUC, cross-burst genuine only | 0.891 | 0.632 |

**The point estimate moved down, and the measurement cannot resolve it.** Bootstrap over captures
gives 95% CI **[0.469, 0.962]** on the session-4 clean figure. The honest statement is "no
measurable improvement", not "the torch made it worse".

**Removing the bad crops *lowered* the score, which is not a mistake.** The two skin crops (#19,
#20) are both left-eye captures. They score low against everything, so they contribute 20 low
impostor pairs against only 7 low genuine pairs — they drag the impostor distribution down and
inflate the AUC. 0.675 is the figure with that artefact removed.

### The most damning number is not the AUC

**#16 (left) vs #26 (right) = +0.8104.** Two different irises of the same person, both cleanly
cropped, both in focus, scoring *above* the clean genuine median of +0.7147. Drop-one confirms how
much rests on that single image: removing #16 alone moves AUC 0.723 -> 0.822. #16 is a **good**
crop — the residual failure here is the model, not the localiser.

### The localiser is still the immediate blocker, and it is worse than 13%

Session 4 mis-localisations, confirmed by eye on the crops the model was actually fed:

| template | reported | what it actually is |
|---|---|---|
| #19 | 741 px | eyebrow and forehead skin, no iris disc |
| #20 | 354 px | eyelashes and brow, no iris disc |
| #18 | 564 px | iris present but loose — occupies the middle third, rest is sclera and lid |

All three passed every gate. That leaves user 1 with **two** clean left-eye crops, #16 and #17, and
**the entire impostor distribution rests on those two images.** "13/15 usable" hides this. Fixing
the localiser is the prerequisite for any further capture experiment.

### This was not the paired A/B that was proposed

One torch set, compared against a recorded number from images that no longer exist on disk, ~66
minutes apart, ambient light unrecorded. Re-enrolment deletes the previous capture set: sessions
0–3 are gone from `data/uploads/iris/`, so the harness now reports one session where it used to
report four. **Anything to be re-measured must be re-measured before the next enrolment.**

The real test is still available: same three eyes, torch off, same distance, back to back with this
set, so both halves live in the same gallery and the harness splits them itself.

*(Annulus texture is not carried forward. The session-4 figure was computed with a different metric
— CLAHE |Laplacian| mean over the iris ring — and is not comparable to the 1.64 recorded below.)*

Comparison is pipeline-consistent: the 0.809 run was produced at 22:31 CET, after the last
`iris_roi.py` edit at 22:08 CET.

## 2026-08-01, THE BACK CAMERA WORKS: AUC 0.809. THE PREDICTION BELOW WAS WRONG.

Session 3, 15 captures on the **rear camera** (autofocus, better optics), same three accounts:

| session | camera | median iris | median focus | annulus texture | **ROC AUC** |
|---|---|---|---|---|---|
| 1 | selfie | 110 px | 30.7 | 0.94 | 0.671 |
| 2 | selfie | 333 px | 93.9 | 1.13 | 0.614 |
| **3** | **rear** | **476 px** | **~128** | **1.64** | **0.809** |

**I predicted this would not happen.** The stated prediction was that the rear camera cannot change
the spectrum, so annulus texture would stay near 1.0 and AUC near chance, and that texture — not AUC
— was the discriminating measurement. Texture rose 45% (1.13 -> 1.64, max 2.36) and AUC went to
0.809. The melanin argument was right that visible light carries less iris texture on a dark brown
iris; it was wrong that the front camera's optics were not *also* a limit. Both were binding, and
optics was the one that could be fixed.

For the first time the distributions actually separate: **impostor max +0.6099 sits below the
genuine median +0.6317.**

### It survives the two confounds that killed earlier results

**Burst structure.** Each account's 5 captures are one ~30 s burst, so same-eye pairs are usually
also same-burst pairs — the confound that made the session-0 time-gap correlation meaningless.
Decomposing session 3:

| | n | median |
|---|---|---|
| genuine, same eye AND same burst | 30 | +0.5950 |
| **genuine, same eye, DIFFERENT burst** (user 2 vs user 5, 3 min apart) | 25 | **+0.6978** |
| impostor, different eye | 50 | +0.4585 |

Cross-burst genuine pairs score **higher** than same-burst ones, which is the opposite of what a
burst artefact produces. **AUC on the confound-free subset alone is 0.891.**

**Corneal reflection.** The crops are visibly dominated by a reflection of the room and phone screen
in the cornea — the same "matching the scene" failure as the original full-frame bug, relocated
inside the iris disc. Inpainting the brightest pixels and re-embedding:

| | AUC |
|---|---|
| unmodified | 0.812 |
| brightest 12% inpainted | 0.787 |
| brightest 25% inpainted | 0.780 |

The separation is not carried by the specular highlights. **Partial evidence only** — masking the
brightest quartile removes the highlights but not the darker reflected scene content, which is still
plainly visible in `data/iris_review/texture_comparison.png`.

### Two real problems this exposed

**1. The localiser mis-fires at large radii — 2 of 15 (13%).** Templates 58 and 59 returned
"734 px" and "843 px" irises that are actually crops of eyelashes and eyelid skin, with no iris disc
at all, and they passed every gate. The AUCs above exclude them (`0.812` is the 13-crop figure;
`0.809` is all 15). A 13% silent mis-localisation rate is a fail-open hole of the same kind
`iris_roi.py` was written to close, and it must be fixed before any of this is trusted: the
`not_an_iris` darkness gate does not catch a dark eyelash region.

**2. Front and rear captures are not comparable, and nothing currently says so.** Selfie captures are
mirrored and rear captures are not. Iris texture is chiral, so a mirrored enrolment cannot match an
unmirrored probe — which is why the cross-session AUC is 0.531, near chance, while within-session-3
is 0.809. The model version string has no camera term, so today a user who enrols on one lens and
pays on the other silently fails. This needs the same treatment the `-roi` suffix got.

### Status

Genuinely promising and **not yet trustworthy**. Fix the mis-localisation and the mirroring tag,
re-measure, and only then talk about a threshold. Iris stays on `demo`.

## 2026-08-01, FINAL CAPTURE EXPERIMENT: ISO-COMPLIANT CAPTURES DID NOT HELP, AND THE TILL CHARGED
## THE WRONG CARD

The camera preset was raised (720 -> **2448 px wide**) and 15 captures retaken. This is the last
untested capture variable, and it is now tested.

| session | frame | median iris | median focus | genuine | impostor | **ROC AUC** |
|---|---|---|---|---|---|---|
| 0 (07-31) | 720 | 128 px | 21.3 | +0.7286 | +0.7517 | 0.426 |
| 1 (08-01 19:07) | 720 | 110 px | 30.7 | +0.8138 | +0.7410 | **0.671** |
| 2 (08-01 19:47) | **2448** | **333 px** | **93.9** | +0.7674 | +0.7126 | **0.614** |

**Capture quality is no longer a defensible explanation.** Session 2 iris diameters run 197–476 px
against ISO/IEC 19794-6's 100 px floor and 200 px recommendation — 14 of 15 clear the
*recommendation*, not just the floor — with focus roughly triple session 1's. Tripling the iris
pixel count moved AUC **from 0.671 to 0.614, i.e. slightly down**. Within these sample sizes that is
a wash, and a wash is the finding: **resolution is not the constraint.**

Every capture-side lever has now been pulled — crop to the disc, quality gates, focus, and
resolution — and the best AUC ever measured is 0.671, from the *low*-resolution session.

### The till charged the wrong person, with real Stripe test-mode payments

Three identifications against the fresh high-resolution gallery, seller `Sellera`:

| # | eye scanned | matched | similarity | runner-up | margin | outcome |
|---|---|---|---|---|---|---|
| 1 | **left** | **user 5 (right eye)** | 0.7439 | 0.6881 | 0.0558 | **WRONG — charged €25.00** |
| 2 | right | user 5 (right eye) | 0.8921 | 0.8275 | 0.0646 | correct, charged €25.80 |
| 3 | left | user 1 (left eye) | 0.8220 | 0.7529 | 0.0691 | correct, charged €25.80 |

Transactions 16, 17, 18 — all `succeeded`, all real `pi_...` payment intents.

**This is strictly more dangerous than the state it replaced.** On 07-31 every scan came back
AMBIGUOUS and the guard refused all of them with 409; nothing could be charged. The higher-resolution
captures widened the best-vs-runner-up margin to 0.056–0.069 — *just* past `MATCH_MARGIN=0.05` — so
scans now clear the guard and complete. They did not become more *correct*: one in three matched the
wrong identity and took money from the wrong card. Better captures bought confidence, not accuracy,
and confidence is the half that turns a refusal into a false charge.

Iris returned to `IRIS_RECOGNIZER_BACKEND=demo` immediately afterwards.

### The mechanism, measured: there is no iris texture in these images to recognise

The owner spotted this by eye and it holds up under measurement. Local high-frequency energy in the
**iris annulus alone** — pupil and limbus excluded, i.e. the "100% iris" region and nothing else:

| | n | mean iris texture |
|---|---|---|
| reference photo of a light-coloured iris | 1 | **5.17** |
| session 0 — 720 px frames | 7 | 0.90 |
| session 1 — 720 px frames | 15 | 0.94 |
| session 2 — **2448 px frames, 333 px median iris** | 15 | **1.13** |

**A ~5x texture deficit that resolution does not touch.** Tripling the frame width and the iris
diameter moved measured texture from 0.94 to 1.13 — nothing. The crops are not blurry renditions of
iris structure; the structure was never recorded. `data/iris_review/texture_comparison.png` shows it
directly: apply the same aggressive local contrast boost (CLAHE, clip 6.0) to both, and the
reference erupts into crypts and furrows while our best capture — #42, 374 px iris — resolves into
**sensor grain plus two reflections of the phone**, and nothing else.

This is the mechanistic explanation for every number above. AUC could not move because there was no
identity signal in the input for any threshold, crop or model to work with. It also disposes of the
"crop tighter on the iris" idea: the measurement above *already* isolates the annulus, and cropping
more precisely onto a featureless region yields a featureless region.

**Why, physically:** melanin is strongly absorbing in visible light, so on a dark brown iris the
crypts and furrows modulate almost none of the reflected light. Between roughly 700–900 nm melanin
becomes far more transparent and the same structure becomes high-contrast — which is why essentially
all deployed iris biometrics uses near-infrared illumination, and why CASIA is an NIR dataset. The
reference image works partly because it is a *light-coloured* iris, where the texture is visible in
the visible band.

**Consequence for the model swap:** a visible-light-trained matcher (IrisFormer/UBIRIS.v2) is at
least in-domain and would beat this NIR checkpoint, but it cannot recover information the sensor
never captured. **The sensor is the higher-leverage fix, and it should come first**: an NIR camera
(an IR webcam with its IR-cut filter removed plus an 850 nm LED is the cheap version) is what puts
texture into the image. Swap the model after there is signal to model.

### What this closes

The retake hypothesis is dead in all three of its forms — framing, focus, resolution. What remains
is the model, and the two facts that predict this result were known from the start: the checkpoint is
CASIA/near-infrared, and the subject has a dark brown iris under visible light, where melanin is far
more opaque and carries far less texture. **No amount of capture engineering fixes a spectrum
mismatch.** The route is the visible-light matcher below, or an NIR sensor.

## THE RETAKE TEST, RUN 2026-08-01: AUC 0.426 -> 0.671, STILL UNUSABLE

Fifteen new captures, five each of three accounts (left eye on `Left019`, right eye on
`Rightproton` and `Rightprotonme` — laterality read off the frames and then confirmed by the owner),
all within three minutes.

| | captures | median iris | median focus | genuine | impostor | **ROC AUC** |
|---|---|---|---|---|---|---|
| session 0 (07-31) | 7 | 128 px | 21.3 | median +0.7286 | +0.7517 | **0.426** |
| session 1 (08-01) | 15 | 110 px | 30.7 | median +0.8138 | +0.7410 | **0.671** |
| cross-session | — | — | — | median +0.5764 | +0.5527 | **0.567** |

**The retake did not do what it was supposed to do.** The iris got *smaller*, not bigger — median
110 px against 128 px — and three of the fifteen (90, 96, 96 px) fall below the ISO 19794-6 100 px
floor. Nothing came near the 222 px the guide ring coaches. What did improve is **focus**: median
30.7 against 21.3, no capture below 23.

So AUC moving 0.426 -> 0.671 is attributable to sharper captures, not larger ones. That is a real
move off chance and it is the first time the genuine median has sat above the impostor median. It is
also nowhere near usable: at 0.671, with 105 non-independent pairs from 15 images, and with the best
threshold in the sweep (0.75) giving TAR 75% at **FAR 48%**.

**A prediction I made in advance was wrong, and it matters.** I said that if capture conditions
dominate, sharper captures would push *all* similarities down, genuine included. They went **up**
(genuine mean 0.71 -> 0.80). The per-image focus correlation from session 0 did not transfer. What
did hold is the broader claim: session 1's pairs were all shot inside three minutes and score
0.74–0.81, while the same eyes across two days score 0.55–0.58. **Elapsed time and changed conditions
move the score far more than eye identity does** — cross-session AUC is 0.567, barely off chance.

### The live till log is the strongest evidence, and it is not a lab number

Four identifications were attempted against the freshly enrolled gallery. **All four returned
AMBIGUOUS** and refused with 409:

| best | runner-up | gap |
|---|---|---|
| 0.8804 (user 1, left) | 0.8784 (user 2, right) | **0.0020** |
| 0.9063 (user 2, right) | 0.8806 (user 1, left) | 0.0257 |
| 0.8837 (user 5, right) | 0.8756 (user 2, right) | 0.0081 |
| 0.9198 (user 1, left) | 0.9189 (user 5, right) | **0.0009** |

Every scan matches *everyone* at 0.88–0.92, left eye and right eye alike, separated by as little as
0.0009. **The only thing preventing a wrong card being charged is `MATCH_MARGIN=0.05`**, the
ambiguity guard — which is firing on 100% of scans. Iris at the till today is not "sometimes wrong";
it is refusing every transaction, and it would charge a random enrolled user if the margin were
narrowed to let anything through.

(`Sellera` has **zero** iris templates — it was never enrolled — so nothing could ever match it.
That is the account's state, not a model failure.)

### Verdict

The retake answered its question. Capture quality was *not* the whole problem: fixing focus bought
0.245 of AUC and left the system unusable. The remaining gap is the model, and the route below —
a visible-light-trained matcher — is what addresses it. **Iris went to
`IRIS_RECOGNIZER_BACKEND=demo` on 2026-08-01.** Disarming it required
`scripts/reset_modality.py --modality iris`, because a 512-d torch index cannot be loaded by a 256-d
demo recognizer and the backend refuses to start on the mismatch; the 24 capture files and their
rows survive, so every number here stays reproducible.

## The 720p ceiling — found 2026-08-01, after the retake

**The resolution limit was never the camera. It was `ResolutionPreset.high` in
`capture_camera.dart`, which is 720p.** Every capture ever measured here is 720x1280, front and back
camera alike. That is why "hold the phone closer" was the only lever available, and why the front
camera's fixed focus capped it: at 720 wide, an ISO-recommended 200 px iris needs the eye nearer
than that lens can focus.

Raising the preset removes the constraint without asking for a closer hold. But **the preset could
not be raised on its own** — a sweep of the same capture rescaled found that above ~1620 px wide,
`locate_iris` returned `no_iris_found` at *every* resolution. Hough's `param1`/`param2` are absolute
Canny and accumulator thresholds and its votes disperse as the radius grows, so the detector was
silently calibrated to 720p. Changing only the camera preset would have made every capture fail.

**Fix (`iris_roi.py`):** detection and all five gates run on a copy scaled to `_WORK_WIDTH = 720` —
the width they were calibrated on — and only the final crop is mapped back and taken from the
full-resolution frame. Focus is deliberately still scored at working resolution, because Laplacian
variance is not comparable across resolutions and `min_focus` was measured at 720. Frames at or
below 720 are untouched, so nothing about the existing measurements moves.

| capture width | iris crop | locate_iris | what the model sees (it always resizes to 224x224) |
|---|---|---|---|
| 720 (all data above) | 104 px | 49 ms | **upscaled** to 224 — interpolated mush |
| 1620 | 234 px | 229 ms | ~1:1 |
| 2160 | 306 px | 359 ms | downsampled, real detail averaged in |
| 4000 | 578 px | 1069 ms | downsampled hard, diminishing returns |

The knee is ~1620–2160. The model input is 224x224 regardless, so the win is *escaping the upscale*,
not maximising pixels; past ~2160 the extra data is mostly latency and upload size.
`capture_camera.dart` now asks for `max` and walks down `ultraHigh -> veryHigh -> high` if the device
refuses a preset, so a camera that cannot open one degrades instead of leaving a dead capture screen.

**Untested at the time of writing:** no real high-resolution capture has been taken. The sweep above
upscales a 720p original, which cannot add detail — so it proves the *detector* now works at any
size, and proves nothing about whether more real iris texture moves the AUC. That is the next
measurement, and the prediction from the retake is that it will help less than it looks like it
should.

## MEASURED 2026-08-01 (second pass): THE SIMILARITY IS A CAPTURE-CONDITION SIGNAL

`scripts/iris_pair_eval.py` reproduces the AUC 0.426 result below exactly (same n=9/12, same
min/median/max), which validates the harness. It then corrects two things and adds one.

**Corrected — laterality is not what the account names say.** `Rightproton` (user 2) and
`Rightprotonme` (user 5) are the **same physical eye**, verified on the full frames by nose position,
which is stable under camera mirroring: in every user-2 and user-5 capture the nose sits lower-right
of the eye, in every user-1 capture lower-left. All four of user 1's captures are one eye and all
four of user 2's are the other, so the impostor construction itself was sound. But grouping by
*account* would score 2-vs-5 as an impostor pair. The harness groups by eye, mapped in `EYE_OF_USER`.

**Corrected — the captures are not 92 px.** Measured per file through the shipped cropper:

| template | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| iris diameter px | 98 | 92 | 150 | 134 | 128 | 132 | rej | 112 | rej |

Median **128 px**, max 150 px. 92 px was the *minimum*, not the typical capture, and **five of seven
usable captures already clear the ISO/IEC 19794-6 100 px floor.** So "the phone was held too far
away" does not explain AUC 0.426 — the retake test is still worth running (nothing reaches the
200 px recommendation) but it is no longer the obvious fix. Two captures are rejected `not_an_iris`.

**Added — the score is a property of the image, not of the pair.** Mean similarity of each capture
against all six others:

| template | 19 | 21 | 18 | 20 | 16 | 17 | 23 |
|---|---|---|---|---|---|---|---|
| eye | B | B | A | A | A | B | B |
| **mean similarity** | .772 | .760 | .751 | .734 | .720 | .719 | **.596** |
| focus (Laplacian var) | 19.2 | 18.7 | 19.3 | 24.1 | 25.3 | 21.3 | **40.7** |
| crop mean brightness | 49 | 57 | 57 | 43 | 58 | 51 | **102** |

Spread of the per-image means: **0.176**. Genuine-minus-impostor mean difference: **0.019**. *Which
image is in the pair matters about nine times more than whether it is the same eye.* Template 23 —
the one sharp, bright capture — sits at the bottom against **everything**, including its own eye.

The per-image mean tracks capture-condition proxies: r = **−0.976** against focus (−0.783 with 23
dropped, so it is not only the leverage point) and −0.901 against crop brightness. Those proxies are
collinear with each other and n=7, so **which** condition drives it is not separable here. The
supported claim is the weaker, sufficient one: **similarity is dominated by capture conditions rather
than by iris identity.** The likely mechanism is the standard out-of-distribution one — off-manifold
inputs collapse toward a common direction, blurrier ones furthest — which matches the pre-ROI finding
that 21 unrelated captures had median 0.688.

**A prediction, stated before the retake so the result cannot be read backwards:** if this is right,
sharper and larger retake captures push **all** similarities down, genuine ones included. A drop in
genuine scores is therefore not a regression, and **AUC is the only number that answers the question.**

*Rejected as confounded:* similarity also correlates with the minutes between two captures
(r = −0.411), but the captures were shot A-then-B each round, so all three sub-5-minute pairs are
impostor pairs and the short-gap-genuine cell is empty. That correlation is a restatement of the AUC
result, not independent evidence. The retake protocol below fills the empty cell.

**The crops themselves are correct.** All seven accepted crops were dumped and inspected: the circle
sits on the limbus, not the pupil or a lash shadow, and the iris fills the frame. The cropper is not
the problem. What is visibly dominant inside each crop is a large specular reflection of the phone
screen — the same blue rectangle in six of seven, and a different white blob in template 23, the
outlier. Suggestive, not measured; the retake should suppress it (see the protocol).

**What the exact reproduction does and does not validate.** Matching the old run's n=9/12 and its
min/median/max to four decimals validates the *pipeline* — crop, embed, pair, score. It does not
validate the eye-regrouping: template 22 is rejected by the gates, so user 5 contributes no usable
capture and grouping by eye happens to produce the identical pair set as grouping by account on this
data. The regrouping stays untested until user 5 has a usable capture.

Reproduce: `python -m scripts.iris_pair_eval`

## The retake protocol — designed to break the confound above

The old captures cannot separate eye identity from capture conditions, because the two are
correlated by how the session was shot. The retake must populate all four cells:

|  | short gap | long gap |
|---|---|---|
| **same eye** | *empty in the old set* | present |
| **different eye** | present | present |

- **Five captures per eye, in blocks** — A A A A A, then B B B B B. The blocks are what create
  short-gap *genuine* pairs, the missing cell.
- **Two sessions, ≥1 hour apart, in different lighting.** Session 2 supplies long-gap genuine and
  short-gap impostor. `iris_pair_eval` cuts sessions at gaps over `--session-gap` minutes and reports
  within-session, cross-session and pooled separately. **The within-newest-session block answers the
  retake question; the pooled number does not.**
- **Reposition and re-focus between every capture.** Consecutive shots from a fixed pose are a
  self-similarity upper bound, not a re-capture.
- **Fill the guide ring** — the inner circle in `_GuidePainter` is where the iris should sit, and at
  0.154 of a 720 px frame it produces a ~222 px iris, i.e. the ISO recommendation. Gate arithmetic
  clears this: `iris_max_radius_frac=0.200` allows r up to 144 px against the required 111, and the
  1.05x crop box at 117 px cannot trip `iris_clipped` on a centred eye. **But see the focus warning
  below — expect to back off from the ring, not fill it exactly.**

### The focus gate is likely to be the binding constraint, not the radius gate

Template 18 (a real 150 px capture) was centre-zoomed to simulate holding the phone closer, then run
through `locate_iris`:

| simulated framing | iris diameter | result |
|---|---|---|
| as shot | 150 px | accepted, focus 18.5 |
| x1.2 | 180 px | accepted, focus 12.5 |
| **x1.5** | **222 px — the ISO recommendation** | **rejected `out_of_focus`, focus 7.4 vs floor 8.0** |
| x1.8 | ~266 px | rejected `no_iris_found` |

The detector *localises correctly at the target size* — at x1.5 it returned radius 111.0 with healthy
contrast 0.431, so the radius window and `minDist` are not the problem. What fails is the focus gate,
by a hair.

**This is a simulation and it overstates the problem**: upscaling cannot add detail, so Laplacian
variance necessarily falls, whereas a genuinely closer capture resolves more real texture. It does
not predict a real 222 px capture will be rejected. What it does say is that **focus, not iris size,
is what the retake will run into**, and there is a physical reason to expect that — a 222 px iris on
a 720 px frame puts the eye near or inside the front camera's minimum focus distance.

So the protocol is *not* "fill the ring at all costs". It is: **get as close as the app will accept.**
If the app says the eye is blurred, back off slightly and re-shoot. The measurement wants the largest
*in-focus* iris this camera can produce, whatever that turns out to be — and if that is ~180 px
rather than 222 px, that is itself the finding.

**Do not lower `iris_min_focus` to make captures pass.** That gate is the one standing between this
and the fail-open behaviour documented above, and config.py already records what happened the last
time a gate was tuned to fit the captures that were on hand (a wave of palm false rejects).
- **Turn the phone away from windows and lamps** so the corneal reflection moves or shrinks. If
  similarity is partly reflection matching, varying it across captures is what exposes that.

One enrolment flow stores one file (`iris_enroll_captures=1`), and re-enrolling deactivates the
previous gallery but leaves the file and its row on disk — so five enrolments per eye per session.
Setting `IRIS_ENROLL_CAPTURES=5` turns that into one five-shot flow, since the app reads
`expected_captures` from the backend.

## MEASURED 2026-08-01 (first pass): THE MODEL DOES NOT DISCRIMINATE ON THIS CAMERA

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
