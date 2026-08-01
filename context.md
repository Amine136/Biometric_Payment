# Biometric Payment — context for someone starting cold

Pay in a shop with a palmprint or an iris scan instead of a card. A FastAPI backend, a Flutter
app, SQLite, and FAISS for 1:N biometric search. Originally specified in
`Architecture_Biometrique_Iris_Palmprint.pdf` (a non-technical report); this document describes
what was actually built.

---

## 1. The one rule that shapes everything

**The seller comes from the session. The payer comes from the biometric scan. They are never the
same lookup.**

The app is a till. A shop assistant is signed in, keys in an amount, and scans **the customer's**
hand or eye. The customer is not signed in and never touches the phone beyond presenting a palm.

So on `POST /payment/charge`:

- `seller_user_id` ← the JWT holder
- `payer_user_id` ← whoever the FAISS search identifies

If identification fails, the request **fails**. It must never fall back to charging the session
user — that would silently bill the shop assistant. Every design decision below follows from this.

A second consequence: **the scan and the charge are one request.** The app never receives an
identity and then asks to charge it, because that round trip would let a client claim a customer it
never scanned.

---

## 2. Current state

| Area | State |
|---|---|
| Backend | Complete. 83 tests pass. |
| Flutter app | Complete. 23 tests pass, analyzer clean. |
| Payments | Stripe test mode verified against the live test API; **currently on `mock`**. |
| Palmprint | Real model integrated and exercised on a physical phone. Plumbing verified. |
| Iris | **Still simulated** (`IRIS_RECOGNIZER_BACKEND=demo`). No iris model supplied. |
| **Blocker** | **Palm recognition does not discriminate on real captures yet — see §12.** |

The payment path — enrol → identify → charge → decline handling — has been exercised end to end
with real Stripe test-mode calls, against the real palm model on synthetic hands, and on
**2026-07-25 against real human palms on a physical phone**: 7 charges completed, 6 with
payer ≠ seller.

**The plumbing is verified. The biometrics are not.** In that field test different people's
templates scored up to **0.418** against each other while the accept threshold is **0.372** — the
genuine and impostor distributions overlap, so those successful charges are *not* evidence that
anyone was correctly recognised. The cause is capture technique, diagnosed down to the mechanism,
and needs no code change. **Read §12 before trusting any palm match.**

---

## 3. Layout

```
backend/
  app/
    main.py              FastAPI app; loads recognizers + FAISS indexes at startup; /health
    config.py            pydantic-settings; every threshold and backend flag lives here
    models.py            SQLAlchemy ORM
    schemas.py           Pydantic request/response
    security.py          argon2 hashing, JWT, get_current_user
    routes/
      auth.py            /auth/*
      biometrics.py      build_router(modality) — iris.py and palm.py are the same code, bound
      iris.py palm.py    to a different modality
      payment.py         /payment/*
    services/
      recognition.py     ← THE SEAM. Recognizer protocol + registry, backend PER MODALITY
      palm_arcface_recognizer.py  ← the real palmprint model lives behind the seam here
      demo_recognizer.py fake, still in use for iris
      stub_recognizer.py thumbnail embedding, used by automated tests
      torch_recognizer.py unused scaffold, kept for a future iris checkpoint
      faiss_index.py     IndexIDMap2(IndexFlatIP) per modality; add/search/rebuild
      enrollment.py      embed → template rows → index add (a *gallery*, not one row)
      identification.py  1:N search + the match policy
      payments.py        PaymentProvider protocol + MockProvider + StripeProvider
  models/palm_arcface/   VENDORED AS SUPPLIED: roi.py + config.json + palm_arcface.pt
  scripts/
    rebuild_indexes.py   rebuild from the DB, optionally re-embedding stored images
    reset_modality.py    retire every enrolment for a modality and drop its index
    palm_diagnostics.py  is the enrolment any good? ROI position + intra/inter similarity (§12)
  data/app.db            SQLite; also data/indexes/*.index
  tests/                 83 tests
mobile/lib/
  core/                  api_client.dart (Dio + JWT), config.dart, server_address.dart
  screens/               auth, home, enroll, payment, card_setup, history
  widgets/               capture_camera.dart (shared), amount_keypad, result_dialog,
                         server_address_dialog
  state/providers.dart   Riverpod
```

---

## 4. The two seams

Both exist so the thing behind them can be swapped without touching routes or UI.

### Recognition — `services/recognition.py`

```python
class Recognizer(Protocol):
    modality: str        # "iris" | "palm"
    dim: int
    model_version: str
    def embed(self, image_bytes: bytes) -> np.ndarray: ...   # L2-normalised float32[dim]
```

Selected **per modality** — `PALM_RECOGNIZER_BACKEND` / `IRIS_RECOGNIZER_BACKEND`, each falling
back to `RECOGNIZER_BACKEND`. Per-modality because the two are at different stages: palm runs the
real model at 512 dimensions while iris is still fake at 256, and one global flag could not say
that.

- **`palm_arcface`** — the real palmprint model, in use now. ResNet-18 trunk + ArcFace (the head is
  training-only and ignored), 512-d unit vectors, preceded by the supplied OpenCV ROI extraction.
- **`demo`** — still in use for iris. Snaps every image onto one of 5 fixed identities by average
  brightness. Not recognition at all. Practical consequence for iris: **enrol and scan under
  similar lighting**, or the scan lands on a different slot and returns `NO_MATCH`.
- **`stub`** — thumbnail embedding. Used by the automated tests.
- **`torch`** — unused ResNet50 scaffold, kept for a future iris checkpoint.

**Nothing outside `palm_arcface_recognizer.py` and `torch_recognizer.py` imports torch.** That is
the point, and it held: adding the real model required no change to any route or Flutter file for
the *embedding* itself. What did change was everything the model's own requirements imply — a
gallery instead of one template, quality-gate rejections as a new error class, and capture guidance
in the UI. A seam isolates the model; it cannot isolate the model's preconditions.

`embedding_dim` (256) now governs **only** the stub and demo backends. The palm model declares 512
in its own `config.json`, and `faiss_index` derives each index's dimension from
`get_recognizer(modality).dim`, so the two cannot drift apart.

### The palmprint model — `services/palm_arcface_recognizer.py`

Vendored **as supplied** in `backend/models/palm_arcface/`: `roi.py`, `config.json`,
`palm_arcface.pt`. All three must stay together and `roi.py` must not be edited — its preprocessing
has to match training byte-for-byte or every embedding is meaningless.

Pipeline: grayscale → Otsu segmentation → largest connected component → `minAreaRect` for rotation →
the frame edge with the most mask contact locates the wrist → largest inscribed circle in the wrist
half locates the palm centre → one affine warp to 224×224 → CLAHE → background zeroed. Then 224×224
grey replicated to 3 channels, ImageNet-normalised, ResNet-18 → Linear(512,512) → BatchNorm1d →
L2 normalise.

Two implementation details that are load-bearing and easy to "tidy" into bugs:

- **`.eval()` is mandatory.** The neck ends in `BatchNorm1d`; in train mode it would normalise by
  batch statistics and silently corrupt every embedding. Nothing would raise — scores would just
  quietly degrade. Pinned by a test.
- **Uploads are written to a temp file and passed to `roi.palm_roi()` as a path**, not decoded in
  memory. `cv2.imread` applies EXIF orientation, `cv2.imdecode` does not, and phone captures carry
  orientation tags. The consequence is *not* a sideways hand — `roi.py` normalises rotation itself —
  it is that the frame's **width** changes, and `roi.py` rescales to 400px wide and measures the
  palm radius in that frame. So the same photo read at 720 wide vs 1280 wide yields different
  radii from the same hand, and `radius` is exactly what the `palm_too_small` gate tests. Also
  pinned by a test.

#### CAPTURE REQUIREMENTS — not optional, and enforced in the app

Two hard preconditions inherited from the training data:

1. **The wrist/forearm must run off the edge of the frame.** Edge contact is how the algorithm
   decides which end is fingers and which is wrist. A hand floating fully inside the frame is
   rejected as `no_border_anchor`.
2. **Plain bright background** (white wall, sheet of paper). Otsu assumes the background is
   *brighter* than the hand.

Also: palm facing the camera, fingers visible, hand roughly filling the frame, rotation up to ±30°
is fine, even lighting.

> **The dangerous failure mode is a dark background, and no quality gate catches it.** The Otsu
> threshold is inverted (`THRESH_BINARY_INV`), so it keeps whatever is *darker* than the background.
> A bright hand over a dark desk therefore segments **the desk**. This was measured on the four palm
> captures already in `data/uploads/palm/`: all were taken over a laptop keyboard, three passed
> every gate with plausible radius and background fraction, and the ROI returned crops of the
> keyboard — from which the model produced perfectly confident 512-d embeddings of furniture.
> Verified directly: mask interior mean brightness 37 (the keyboard), exterior 143 (the hand).
> Those templates were retired rather than re-embedded, which is why `reset_modality.py` exists and
> why `--re-embed` was the wrong tool. This is also why the capture guidance in the app is
> load-bearing rather than cosmetic: a dark background does not error, it lies.
>
> **This then happened again in the field**, over a tiled floor with a chair frame and shoes at the
> edges of frame — roughly one enrolment crop in nine was actually a palm. It is the dominant
> real-world failure mode, not a curiosity. See §12.

#### Left and right hands are different identities

The model treats a mirrored left palm as a right palm. **Never horizontally flip a capture.**
Enrolment binds one gallery to one user; enrol whichever hand the customer will present. Repeating
the flow *replaces* the gallery rather than adding to it, so enrolling both hands under one account
would mean re-enrolling and losing the first — acceptable for a demo, and the reason the flow asks
for one hand.

### Payments — `services/payments.py`

`PaymentProvider` with `ensure_customer` / `create_setup_intent` / `sync_payment_method` / `charge`,
selected by `PAYMENT_PROVIDER`:

- **`mock`** — attaches a fake visa 4242, always succeeds, no keys, no network.
- **`stripe`** — Stripe test mode. Needs `STRIPE_SECRET_KEY` on the server and
  `STRIPE_PUBLISHABLE_KEY` compiled into the app.

**Cards are never stored.** The DB holds `stripe_customer_id` / `stripe_payment_method_id` /
`card_brand` / `card_last4` only. No PAN ever reaches this code.

Charges are `off_session=True` — the customer presented a palm, not a phone — which is why a card
must be attached **in advance**, at enrolment. A user with biometrics but no card is identifiable
at the till but not chargeable, and the API says so with a distinct code.

---

## 5. Data model

**`users`** — `id, full_name, email (unique), phone, password_hash, stripe_customer_id,
stripe_payment_method_id, card_brand, card_last4, created_at`

**`biometric_templates`** — `id, user_id, modality, vector (BLOB float32), dim, faiss_id,
image_path, model_version, is_active, created_at`

Separate table rather than columns on `users`, because a user may enrol either modality, both, or
neither, and re-enrol later.

**A user holds several active rows per modality — a gallery, not one template.** Palm enrolment
stores five (at least three usable), because the model is calibrated to score a scan against the
*best* of a person's captures. This is why `enrollment.active_template()` uses `.first()` and not
`.one_or_none()`, and it is the direct cause of the match-policy change in §7.

**`transactions`** — `id, payer_user_id, seller_user_id, amount_cents, currency, modality_used,
match_similarity, status, provider, provider_payment_id, failure_reason, created_at`

Two distinct FKs to `users` — see §1. `status` is `succeeded` | `failed`.

**The DB is the source of truth; FAISS files are a rebuildable cache.**
`scripts/rebuild_indexes.py` reconstructs them, with `--re-embed` when the model changes.

---

## 6. API

Base `/api/v1`. Everything except register/login needs a bearer JWT. Uploads are
`multipart/form-data`.

```
POST   /auth/register          name, phone, email, password
POST   /auth/login             → {access_token, user}
GET    /auth/me                profile + which modalities are enrolled + card on file

POST   /iris/enroll            image(s) → embed → template rows → index.  Enrols THE SESSION USER.
                               repeated `images` field for a gallery, or a single `image`
POST   /iris/verify            image → 1:N search → whoever matches (NOT the session user)
GET    /iris/status            + gallery_size, expected_captures, min_usable_captures
DELETE /iris/enroll            deactivate the whole gallery + drop from index
   ... /palm/* is identical (but wants 5 captures, minimum 3 usable)

POST   /payment/setup-intent   client secret for attaching a card
POST   /payment/confirm-card   persist the attached method
POST   /payment/charge         {modality, amount_cents, currency, image} → identify + charge
GET    /payment/history        transactions where you are payer or seller, labelled by role
GET    /health                 (unprefixed) status, active recognizer, provider, index sizes
```

Note the asymmetry in the biometric routes: **enrol binds to the session user, verify does not.**

Errors arrive as `HTTPException(detail={"code": ..., "message": ...})`, so the code is at
`data['detail']['code']`. Codes the app branches on:

| Code | Meaning | What the seller should do |
|---|---|---|
| `CAPTURE_REJECTED` | the image failed a quality gate; nothing was compared | reframe — see `reason` |
| `NO_MATCH` | nobody cleared the threshold | rescan, or the customer never enrolled |
| `AMBIGUOUS` | two *different people* too close | rescan — charging either is unsafe |
| `NO_PAYMENT_METHOD` | identified, but no card on file | send them to add a card |
| `CHARGE_DECLINED` | Stripe refused | try another card |

These are deliberately distinct outcomes, not one generic error.

`CAPTURE_REJECTED` is the new one and differs in kind: no identification was attempted, so no
transaction is recorded and the fix is the *seller's framing*, not anything about the customer. It
carries a stable `reason` beside the code, plus the measured `info` geometry:

| `reason` | Meaning | Guidance shown |
|---|---|---|
| `no_hand_detected` | segmentation found nothing | plain bright background |
| `no_border_anchor` | hand touches no frame edge | let the wrist run off the bottom edge |
| `palm_too_small` | inscribed radius below `rad_min` | move the hand closer |
| `too_much_background` | crop is >35% background | fill the frame with the palm |

Enrolment adds `INSUFFICIENT_CAPTURES` — too few captures passed the gates. **Nothing is written**
in that case; a short gallery would not fail loudly at enrolment, it would quietly lower that
person's match rate at the till. The detail lists which captures failed and why.

One fix that came with this: the biometric routes previously raised
`HTTPException(422, "some string")` — a bare string, so `data['detail']['code']` was undefined for
capture failures even though the app reads exactly that. All error paths now use the envelope.

---

## 7. Match policy — `services/identification.py`

The safety-critical part. A false accept charges the wrong person's card.

1. Embed, L2-normalise, search top `SEARCH_K=50` by inner product (= cosine).
2. **Collapse the neighbours to one score per person**: a user's score is the best of their
   captures (best-of-K, not a mean).
3. Accept only if the best *person* clears `threshold` (`PALM_MATCH_THRESHOLD=0.372`,
   `IRIS_MATCH_THRESHOLD=0.92`).
4. Reject as `AMBIGUOUS` if `best - runner_up < margin` where the runner-up is a **different
   person** who also cleared the threshold — two people scoring alike means neither is safe to
   charge.
5. Otherwise `NO_MATCH`. Never fall back to the session user.
6. Stale index entries (a `faiss_id` with no active template) are skipped, never promoted.
7. Every decision is logged with its similarities and the candidate count.

**Step 2 is not a refinement, it is a correctness requirement introduced by galleries.** With five
captures per person, the raw neighbour list is dominated by *the same person's* other captures,
which sit close together by construction. Comparing raw neighbour 1 against raw neighbour 2 would
measure how consistently one person scans, not whether two people are confusable — and it would
refuse essentially every genuine scan as `AMBIGUOUS`. `SEARCH_K` matters for the same reason: at
the old value of 5, one person's gallery filled the entire result list, so the runner-up was always
themselves or nothing, and **the ambiguity guard would silently never fire at all**. `IndexFlatIP`
is exact brute force, so a large k is free at this scale.

Thresholds:

- **Palm 0.372** is the model's own calibrated FAR 1% / TAR 98.5% point, measured on identities held
  out of training. The package also ships **0.516** for FAR 0.1% / TAR 94.9% — ten times fewer false
  accepts for roughly one rescan in twenty. FAR 1% means about one impostor in a hundred is
  accepted, and here that charges the wrong person's card. **0.372 was chosen deliberately for the
  demo; 0.516 is the setting to move to before this is anything more.** One line in `.env`, no
  rebuild.
- **Iris 0.92** is still a placeholder tuned for the fake recognizer, not calibrated.
- **`PALM_MATCH_MARGIN=0.05` is a judgement call, not a measurement.** The model package supplies no
  margin figure. Margins are absolute cosine gaps, so a value has to suit its threshold's scale —
  0.02 beside an 0.92 threshold is a far tighter relative guard than 0.02 beside 0.372. Calibrate it
  from real genuine/impostor distributions alongside the threshold.

Threshold logic is tested by injecting vectors straight into the index, bypassing `embed()`, so
those tests stay valid whichever recognizer is installed.

---

## 8. Flutter app

Single app, no roles — any signed-in account can enrol its own biometrics and take payments.
Login is only the app-access gate.

- **State** Riverpod · **HTTP** Dio + JWT interceptor · **Token** flutter_secure_storage ·
  **Routing** go_router with an auth-gate redirect
- `capture_camera.dart` is shared by all four capture flows; only the guide and endpoint differ.
  **The palm guide is deliberately open at the bottom** and its arm channel runs past the screen
  edge, with arrows pointing off it. A closed, centred box — which is what it used to draw — coaches
  precisely the framing that fails `no_border_anchor`. Both palm preconditions are stated in the
  banner on every capture, because neither is guessable and both fail the capture outright.
- Enrolment is profile → biometric capture → card. All three matter: without a card the user can
  be identified but not charged.
- **Palm enrolment collects five captures** with a "Capture N of 5" counter, then uploads them as
  one request. How many is read from `GET /palm/status` rather than hardcoded, so the number lives
  in the server's config. Iris stays single-capture.
- Rejection reasons map to specific guidance (`CaptureReject` in `models.dart`), never a generic
  "try again" — every reason has one concrete cause, and a user shown "try again" repeats the same
  mistake. When a batch partly fails, the app leads with the most common reason in it.
- Payment is amount keypad → scan. One request does both.
- History has two tabs, *purchases* (as payer) and *sales* (as seller), from the same endpoint.

**The backend address is editable at runtime** (`core/server_address.dart`, reachable from the
login screen). It is stored on the device and overrides the compiled-in `API_BASE_URL`. This exists
because the dev backend runs on a laptop whose LAN IP changes with the network; typing an IP beats
rebuilding the APK. Typing a bare host is enough — port 8000 and `/api/v1` are filled in — and
the dialog can probe `/health` before saving.

---

## 9. Running it

Backend (`--host 0.0.0.0` matters, or no phone can reach it):

```bash
cd backend && ../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The palm model needs `torch`, `torchvision` and `opencv-python-headless`. Install the **CPU** wheels
explicitly — the default index pulls a multi-gigabyte CUDA build for nothing:

```bash
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install opencv-python-headless
```

Config lives in `backend/.env` (gitignored). Meaningful flags:

```
RECOGNIZER_BACKEND=demo|stub                 # fallback for any modality without an override
PALM_RECOGNIZER_BACKEND=palm_arcface         # the real model
IRIS_RECOGNIZER_BACKEND=demo
DEMO_SELECTION=content|random                # content = reproducible, brightness-based
EMBEDDING_DIM=256                            # stub/demo ONLY; palm declares 512 itself
PALM_ENROLL_CAPTURES=5 / PALM_MIN_USABLE_CAPTURES=3
PALM_MATCH_THRESHOLD=0.372                   # 0.516 for FAR 0.1% -- see §7
IRIS_MATCH_THRESHOLD=0.92
MATCH_MARGIN=0.02 / PALM_MATCH_MARGIN=0.05
SEARCH_K=50                                  # must exceed captures-per-user x rivals; see §7
PALM_RAD_MIN=0                               # 0 = the package's 34.65
PAYMENT_PROVIDER=mock|stripe
STRIPE_SECRET_KEY=sk_test_...
```

`ENV_FILE` overrides which env file is read. The test suite points it at an empty one, so the suite
cannot inherit local tuning — before that, editing a threshold in `.env` could turn the suite red
with no code change.

App:

```bash
flutter build apk --debug \
  --dart-define=API_BASE_URL=http://<host>:8000/api/v1 \
  --dart-define=STRIPE_PUBLISHABLE_KEY=pk_test_...   # only for PAYMENT_PROVIDER=stripe
```

Tests: `pytest backend/tests` (83) and `flutter test` (23). Both run with no keys and no network —
`test_stripe_provider.py` injects a fake Stripe client. `test_palm_arcface.py` exercises the real
checkpoint on synthetic hands and skips itself if torch/opencv or the model package are absent.

Stripe test cards: `4242…4242` succeeds; `4000 0000 0000 0341` attaches then fails at charge.

**Switching `mock` → `stripe` requires clearing cards saved under mock** (`pm_mock_*`,
`cus_mock_*`); Stripe rejects them and every charge fails confusingly until they are gone. See
README. Going back to `mock` is just the flag plus a restart — no rebuild, because the app asks the
backend which provider is active.

---

## 10. What is left

### Get capture technique right — the actual blocker

**This is the top priority and it is not a code task.** The 2026-07-25 field test (§12) showed
different people's templates scoring up to 0.418 against each other against a 0.372 threshold, so
palm matches currently mean little. Both causes are diagnosed — background contamination and too
much forearm in frame — and both are fixed by reframing, not by editing anything. §12 has the
technique and the four numbers that will confirm it worked.

Until inter-person maximum similarity sits well below the threshold, everything below is premature.

The one device check still outstanding:

- **Whether the guide overlay frames what is actually captured.** `CaptureCamera` wraps the preview
  in `FittedBox(fit: BoxFit.cover)`, so the widget crops whenever its aspect ratio differs from the
  camera's — and the till screen puts the camera in an `Expanded` under a banner, giving it a
  different ratio from the full-bleed enrol screen. The arm-channel arrows point off the *widget*
  bottom, which is not necessarily the *image* bottom. `cover` shows less than it captures, so a
  wrist leaving the screen should also leave the frame, but check it rather than assume it. Given
  that framing turned out to be the whole problem, this is worth more than it first looked.

(The repeated-`images` upload from Dio, previously listed here, is **confirmed working** — see §12.)

### Real-world accuracy is still unmeasured

The vendor measured rank-1 99.7% and TAR 98.5% @ FAR 1% on 63 unseen identities — but gallery and
probe came from the *same capture session*. Enrolling today and paying next week on a different
phone is **unmeasured and will be worse**. Do not put the vendor's numbers in product copy. The
field test cannot substitute for this: its captures were too poor to measure anything about the
model.

### Threshold calibration — still not optional

`PALM_MATCH_THRESHOLD=0.372` is the vendor's calibrated FAR 1% point, so it is a real number rather
than a guess — but FAR 1% on a payment till means roughly one impostor in a hundred charging the
wrong person's card. `0.516` (FAR 0.1%) is one line in `.env`. `PALM_MATCH_MARGIN=0.05` is not
calibrated at all; the package supplies no margin figure. Sweep both against real distributions.

Iris still needs a model *and* a calibrated threshold; 0.92 is a placeholder for a fake recognizer.

### Deliberately not done in this integration

Both are named in the model's own integration spec, and both are genuinely out of scope for wiring a
recognizer in — but they are real, so they are recorded here rather than dropped:

- **Templates are not encrypted at rest.** They sit as float32 BLOBs in SQLite. They are not
  reversible into images, but they are permanently linked to a person and **cannot be reissued if
  leaked** — unlike a password or a card number. Treat them as personal data under whatever rules
  apply locally.
- **There is no liveness or anti-spoofing check. A printed photo of a palm will very likely
  authenticate** — and here that means it will complete a card payment. This is the single largest
  gap between this system and one that could guard anything of value. Any real deployment needs a
  liveness check before it takes money.

### Before anything beyond a demo

`JWT_SECRET` is a dev placeholder; the app permits cleartext HTTP
(`android/app/src/main/res/xml/network_security_config.xml` — delete it and serve HTTPS); storage
is SQLite (swapping to Postgres is a connection-string change); captured images are written to
local disk. No Stripe Connect — funds land in the single platform account and the seller is
recorded but not paid out; Connect (Express onboarding + destination transfers) is the upgrade
path.

---

## 11. Things that will bite you

- **A dark background does not error, it lies.** The single most important one. Otsu is inverted, so
  a bright hand over a dark surface segments the *surface*, and the result passes every quality gate
  with a plausible radius. You get a confident embedding of your desk. Always plain and bright.
  Confirmed twice on real data: once on old keyboard captures, once in the field test where ~1 of 9
  enrolment crops was actually a palm (§12). **Anything dark anywhere in frame is a risk**, not just
  the surface directly behind the hand — a chair leg or a shoe at the edge is enough.
- **Too much forearm and the ROI crops your wrist, not your palm.** `roi.py` hunts for the palm
  between 42% and 96% of the hand's length below the fingertips. A long forearm makes that band all
  arm, so the crop is the wrist crease — consistently, which makes it *look* fine by self-similarity.
  Show only a stub of wrist crossing the bottom edge. Measured in §12: circle at 0.76–0.96 where a
  palm sits at 0.45–0.60.
- **High intra-gallery similarity does not mean enrolment worked.** Cropping the same wrong region
  five times scores well against itself. Always check inter-person separation and eyeball the crops
  too; any single one of the three checks will mislead you (§12).
- **Never horizontally flip a palm capture.** A mirrored left palm *is* a right palm to this model,
  and it treats the two as different people.
- **`SEARCH_K` is a safety setting, not a performance knob.** Set it too low and one person's own
  gallery fills the candidate list, so the `AMBIGUOUS` guard silently never fires. There is a test
  asserting it stays large; if it fails, do not "fix" it by lowering the assertion.
- **`EMBEDDING_DIM` no longer describes the palm model.** It governs stub/demo only. Palm is 512,
  from the package's `config.json`. Setting `EMBEDDING_DIM=512` would not make iris 512-d in any
  useful sense — it would just make the fake recognizer wider.
- **Don't use `--re-embed` after swapping in a model with different capture rules.** It will happily
  re-embed old captures that the new ROI misreads, filling the index with confident vectors of
  nothing. `reset_modality.py` is the right tool; users re-enrol.
- **`demo` recognition (iris only now) is brightness-based.** Enrol and scan under similar lighting
  or you get `NO_MATCH`. With one enrolled user, pure `random` selection makes a successful demo
  nearly impossible — hence `DEMO_SELECTION=content` by default.
- **A charge needs a card attached beforehand.** `off_session` cannot prompt anyone.
- **The first palm request after a restart is slow** (~10s to build ResNet-18 and load the
  checkpoint). Recognizers are cached at startup, so this lands in the boot, not in a sale — unless
  something reset the registry.
- **Never make `/payment/charge` trust a client-supplied identity.** Identification and charge stay
  in one server-side call.
- **FAISS ids are not user ids, and one user has several.** `faiss_id` maps to a template row, and a
  person holds five of them. Anything comparing neighbours must group by `user_id` first. A stale
  index entry pointing at an inactive template is skipped, never charged.
- **The index is derived state.** After changing the model or restoring a database, rebuild it.
- **`/health` is the fastest diagnostic** — it reports the active recognizer, the payment provider
  and the per-modality index sizes. If a request fails, check whether it reached the uvicorn access
  log at all; that separates a network problem from an app problem.
- **`scripts/palm_diagnostics.py` is the fastest way to know whether recognition is real.** A palm
  match that "works" proves nothing on its own — run it before believing any successful scan.

---

## 12. Field test, 2026-07-25 — read this before trusting a palm match

First run against real human palms: debug APK on a physical phone (`CPH2577`), backend on the LAN,
`PAYMENT_PROVIDER=mock`, three accounts enrolled (users 3 Ouni, 4 Amin, 5 Medamin).

### What this proved works

- **The Dio → FastAPI gallery upload.** Five `palm ROI ok:` log lines from a single request, then
  `enroll(palm): user=4 gallery=5 rejected=0` → 201. This was the one seam neither test suite could
  reach — the backend tests post from Python, the Flutter tests never serialise a `FormData`. It
  binds correctly.
- **The whole charge path on real hardware.** 7 charges completed (transactions 5–11), 6 with
  payer ≠ seller. Roughly 130 ms per scan for ROI + forward pass.
- **The partial-rejection path, unprompted.** One capture came back `palm_too_small`, 4 of 5 passed,
  minimum is 3, so enrolment **succeeded with a warning** instead of failing.
- **The ambiguity guard, on a real transaction.** A scan produced
  `best=0.6542 (user=3) runner_up=0.6525 (user=4)` — a gap of **0.0017** between two *different
  people*, both far above threshold. It was refused. **That guard prevented charging the wrong
  person's card**, which is the single best evidence from this session that the safety logic is
  right. (Note the old 0.02 margin would also have caught this one; 0.05 was not what saved it.)

### What it proved does *not* work yet

Similarity between stored templates, computed straight from the DB vectors:

| | intra-gallery (same person) | |
|---|---|---|
| Ouni (4 captures) | median **0.263** | max 0.571 |
| Amin (5 captures) | median **0.101** | max 0.212 |
| Medamin (5 captures) | median **0.454** | max 0.827 |

| inter-person (different people) | median | max |
|---|---|---|
| Ouni vs Amin | 0.064 | **0.418** |
| Ouni vs Medamin | 0.172 | 0.393 |
| Amin vs Medamin | 0.187 | 0.412 |

Threshold is 0.372. **Worst impostor pair (0.418) scores higher than two of the three people score
against themselves.** The distributions overlap, so a match means little. The charges that succeeded
at 0.39–0.80 may well have matched on shared background, not on anybody's hand.

### Two root causes, both measured

**1. Background contamination — the keyboard failure again.** Captures were taken over a tiled floor
with a chair frame and shoes in frame. Rendering the ROI crop beside the original for Ouni's and
Amin's 9 enrolment images showed **1 of 9 centred on a palm**; the rest were metal grid, floor
tiles, a chair leg, a shoe, and forearm. Medamin's later 5, taken after the background was improved,
were better framed but still only 1 of 5 showed palm structure — the other 4 were wrist (cause 2).
Otsu keeps whatever is *darker* than the background, so the largest dark object it finds is the
furniture. This is exactly the mechanism in §4, reproduced live.

**2. Forearm dominance — the ROI finds the arm, not the palm.** `roi.py` looks for the palm as the
largest inscribed circle within the band **42%–96% of the hand's length measured down from the
fingertips** (`BAND_TOP=0.42`). Too much forearm in frame means the lower 58% of the detected shape
*is* forearm, so the circle lands there. That is the dark curved band — the wrist crease — filling
most of the crops.

`scripts/palm_diagnostics.py` reports where it landed as a fraction of hand span (0.0 = fingertips,
1.0 = wrist end; a palm centre sits at **0.45–0.60**). **9 of the 14 enrolled templates were
forearm:**

```
tmpl  user       at   radius  aspect  verdict
  11  Ouni     0.83     61.0    1.90  ** FOREARM, not palm
  12  Ouni     0.75     40.4    1.46  ** FOREARM, not palm
  13  Ouni     0.51     41.2    2.07  ok
  14  Ouni     0.46     55.6    2.33  ok
   6  Amin     0.42     45.0    1.16  ok
   7  Amin     0.87     39.0    0.80  ** FOREARM, not palm
   8  Amin     0.44     90.1    1.76  ok
   9  Amin     0.84     69.7    2.08  ** FOREARM, not palm
  10  Amin     0.77     54.0    1.29  ** FOREARM, not palm
  15  Medamin  0.76     45.9    0.89  ** FOREARM, not palm
  16  Medamin  0.78     40.0    1.89  ** FOREARM, not palm
  17  Medamin  0.96     42.0    3.97  ** FOREARM, not palm   <- aspect 3.97, almost pure arm
  18  Medamin  0.78     45.0    2.01  ** FOREARM, not palm
  19  Medamin  0.83     49.7    0.92  ** FOREARM, not palm
```

Note Amin's gallery mixes 2 real palms with 3 forearms — which is exactly why his intra-gallery
median is the worst of the three at 0.101. A gallery holding two different *objects* cannot agree
with itself.

### The lesson worth keeping

**High intra-gallery similarity is necessary but not sufficient.** Medamin's gallery reached median
0.454, above threshold, and looked like an improvement — but it got there by consistently cropping
*the same wrong region*. Five consistent wrist creases agree with each other beautifully and carry
almost no palm identity. Always check intra-gallery similarity **and** inter-person separation
**and** look at the actual crops. Any one of the three alone will mislead you.

### How to fix it (capture technique, no code change)

- **Plain bright background with nothing else in frame** — white A4, a white wall, a plain sheet. No
  floor tiles, furniture, shoes or clothing at the edges.
- **Show almost no forearm.** Only a short stub of wrist crossing the bottom edge. If much arm is
  visible you are too far back.
- **The palm fills the guide box** and is the largest thing in the picture.
- **Fingers spread and fully in frame** — span is measured from the fingertips, so they must be
  visible.

Aim for "palm print at a border control", not "photo of my arm".

### The numbers that will say it is fixed

Re-enrol everyone (re-enrolling replaces the gallery, so bad captures are discarded automatically),
then run:

```bash
cd backend
python -m scripts.palm_diagnostics                    # the three checks + a pass/fail verdict
python -m scripts.palm_diagnostics --crops out.png    # + every crop beside its original
```

| Check | Target | Field-test value |
|---|---|---|
| Inscribed-circle position | **0.45–0.60** | 9 of 14 at 0.75–0.96 ✗ |
| Intra-gallery median | **> 0.6** | 0.10 / 0.26 / 0.45 ✗ |
| **Inter-person max** | **well below 0.372** | 0.418 ✗ |
| Palm lines visible in the crop | every one | 5 of 14 ✗ |

**Inter-person max is the one that matters for safety.** While it sits above the threshold, false
accepts are possible regardless of how good everything else looks — which is why the script ends on
that number and prints FAIL when it is breached.

Always look at the crops as well as the numbers. A segmentation failure is invisible to the quality
gates — a confident embedding of furniture passes every one — so the picture is the only direct
evidence that the model received a hand.

### Also observed

- **`rad_min` is marginal for this camera, not wrong.** Accepted radii spanned ~36–92 with median
  ~54 against a gate of 34.65; the spec's own recipe (0.55 × median) suggests ~29.7. Across the three
  enrolments 14 of 15 captures cleared it, with one real `palm_too_small`. Left unchanged: the sample
  is far below the ~50 the spec asks for, and lowering it admits smaller palms — fewer pixels on the
  lines that carry identity. The gate is protecting embedding quality, and given cause 2 above, a
  small radius is often a *symptom* of framing rather than something to permit.
- **Apparent palm size varied 2.3× between captures seconds apart** (radius 39 → 90 in one gallery).
  Best-of-K scoring absorbs that, which is precisely why the model wants a gallery.
- **A self-transaction is possible** (transaction 11: payer = seller = user 4). The app has no roles,
  so scanning your own palm while signed in charges you and credits you. Harmless, but it does not
  exercise the payer/seller separation — use two accounts.
- Transactions 1–4 (2026-07-24, similarity ~0.976) predate the real model and come from the demo
  recognizer. Only 5–11 are real-model results.
