# Biometric Payment — Iris & Palmprint

Pay by presenting an eye or a palm. A seller opens the app, keys in an amount and scans the
customer; the backend works out **who the customer is from the biometric alone** and charges their
saved card.

Built from `Architecture_Biometrique_Iris_Palmprint.pdf`.

| Guide | For |
|---|---|
| **[INSTALL.md](INSTALL.md)** | Clean machine → backend running → APK built → installed on a phone → connected. Start here. |
| [START.md](START.md) | The short version, for a phone that already has the app. |
| [TECH_STACK.md](TECH_STACK.md) | What it is built out of. |
| [context.md](context.md) | Deep background, design decisions and field-test results. |
| This file | Why everything behaves the way it does. |

---

## The one rule that shapes everything

> **The seller is identified by their login. The payer is identified by the scan. They are never
> the same source of truth.**

`POST /payment/charge` resolves the payer with a FAISS 1:N search and **never** falls back to the
authenticated session. If it did, the system would just be a normal card app with a camera bolted
on. The test `test_seller_scans_customer_and_customer_is_charged` exists to prove this: it logs in
as seller *B*, scans customer *A*, and asserts the money comes from *A*.

---

## Status

| Part | State |
|---|---|
| Backend (FastAPI, SQLite, FAISS, Stripe) | Complete — 83 tests passing |
| Recognition seam + placeholder recognizer | Complete — real models drop in without touching routes |
| Flutter app | Complete — `flutter analyze` clean, 23 tests passing (Flutter 3.44.7 / Dart 3.12.2) |
| Android / iOS platform config | Generated; camera permissions and the flutter_stripe theme/activity applied |
| Stripe live path | Type-checks against flutter_stripe 11.5.0, **not exercised end to end** (needs real test keys) |
| On-device run | Done — emulator, and a physical phone field test on 2026-07-25 (7 charges, 6 with payer ≠ seller) |
| Palm model | Integrated and armed (`palm_arcface`). Plumbing verified; **recognition accuracy on real captures is not** — see `context.md` §12 |
| Iris model | Integrated (`torch_recognizer.py`), left **off** — no iris-disc crop step and no calibrated threshold yet |

---

## Backend

### Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt
cp backend/.env.example backend/.env      # then edit JWT_SECRET
cd backend
../.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive API docs: <http://localhost:8000/docs> · Health: `/health`

```bash
../.venv/bin/python -m pytest -q      # 83 tests
```

### API

Everything under `/api/v1`. All routes except register/login need `Authorization: Bearer <jwt>`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/auth/register` | create account (also creates the payment-provider customer) |
| POST | `/auth/login` | → `{access_token, user}` |
| GET | `/auth/me` | profile + card + which modalities are enrolled |
| POST | `/iris/enroll` · `/palm/enroll` | enrol **the logged-in user** (multipart: repeated `images` for a gallery, or a single `image`) |
| GET | `/iris/status` · `/palm/status` | is the caller enrolled, gallery size, captures wanted |
| DELETE | `/iris/enroll` · `/palm/enroll` | retire the whole gallery (right to erasure) |
| POST | `/iris/verify` · `/palm/verify` | 1:N search → **whoever the scan points to** |
| POST | `/payment/setup-intent` | client secret for card capture |
| POST | `/payment/confirm-card` | persist the saved card |
| POST | `/payment/charge` | identify + charge, one call (`modality`, `amount_cents`, `currency`, `image`) |
| GET | `/payment/history` | `?role=all\|payer\|seller` |

Failures carry a machine-readable code at `detail.code`, because a seller needs to know whether to
rescan or to give up:

| Code | HTTP | Meaning |
|---|---|---|
| `CAPTURE_REJECTED` | 422 | the image failed a quality gate; nothing was identified or charged. Carries `reason` (`no_hand_detected`, `no_border_anchor`, `palm_too_small`, `too_much_background`) |
| `INSUFFICIENT_CAPTURES` | 422 | enrolment only: too few captures usable, **nothing was stored** |
| `NO_MATCH` | 404 | nobody enrolled matches the scan |
| `AMBIGUOUS` | 409 | two enrolled **people** match too closely to charge either |
| `NO_PAYMENT_METHOD` | 402 | identified, but the customer has no card on file |
| `CHARGE_DECLINED` | 402 | the provider refused the card |

### Match policy — `app/services/identification.py`

A false accept charges the wrong person's card, so the decision is centralised and unit-tested
rather than inlined in a route:

1. top-*k* neighbours by cosine similarity (vectors are L2-normalised, FAISS `IndexFlatIP`)
2. **collapse to one score per person** — a user's score is the best of their enrolled captures
3. **accept** only if the best person's score `≥ threshold`
4. **reject as `AMBIGUOUS`** if a *different person* also clears the threshold and
   `best − runner_up < margin`
5. otherwise `NO_MATCH`
6. never fall back to the session user; a FAISS id the database doesn't have is skipped, not promoted

Step 2 is required, not cosmetic. A person enrols five captures, which sit close together, so the
raw neighbour list is dominated by *the same person* — comparing raw neighbour 1 to raw neighbour 2
would refuse nearly every genuine scan as `AMBIGUOUS`. `SEARCH_K` matters for the same reason: too
small and one gallery fills the list, so the ambiguity guard silently never fires.

Thresholds live in `.env`. `PALM_MATCH_THRESHOLD=0.372` is the palm model's own calibrated
FAR 1% / TAR 98.5% point; **`0.516` gives FAR 0.1%** and is the setting to use before this is more
than a demo, since a false accept charges the wrong person's card. `PALM_MATCH_MARGIN=0.05` is a
judgement call — the model ships no margin figure. `IRIS_MATCH_THRESHOLD=0.60` is provisional and
uncalibrated: the iris checkpoint ships no threshold, and the old `0.92` was tuned for the *fake*
recognizer and would reject every genuine match against a real ArcFace embedding. `MATCH_MARGIN`
(the iris one) moved `0.02 → 0.05` with it, to keep the same guard in relative terms. Both palm
values and the iris one need an FAR/FRR sweep — `scripts/iris_diagnostics.py` runs it for iris.

### Data model

`biometric_templates` is the source of truth; the FAISS index files are a rebuildable cache.

```bash
cd backend
../.venv/bin/python -m scripts.rebuild_indexes              # from stored vectors
../.venv/bin/python -m scripts.rebuild_indexes --re-embed   # re-run the model on stored images
```

No card number is ever stored — only the provider's customer/payment-method references.

---

## Quick start — emulator (the path that is known to work)

```bash
./run-demo.sh
```

Starts the backend, boots the `biopay` AVD, re-establishes the adb tunnel and launches the app.
Then sign in as **seller** `bob@shop.example.com` / `sellerpass123`, pick *Palm payment*, key an
amount and scan. The demo customer `alice@example.com` / `customerpass123` is already palm-enrolled
with a test card, so a charge succeeds immediately.

Two things this machine gets wrong that the script works around, both worth knowing before you
change it:

- **`10.0.2.2` does not reach the host.** The AVD boots a simulated `wlan0` whose `10.0.2.0/24`
  route is more specific than the slirp `10.0.0.0/8` route, so the usual host alias is swallowed.
  The app is therefore built with `--dart-define=API_BASE_URL=http://localhost:8000/api/v1` and
  reaches the backend through `adb reverse tcp:8000 tcp:8000`. **That tunnel does not survive an
  emulator restart** — re-run the script (or the one `adb reverse` line) after every boot. If a
  request fails, check whether it reached the uvicorn access log at all; if it did not, the tunnel
  is missing.
- **Do not build while the emulator runs.** 8 GB of RAM is not enough for both; the OOM killer
  picks the emulator. `mobile/android/gradle.properties` caps the daemon at 2 GB (the Flutter
  template ships `-Xmx8G`), but still stop the emulator before `flutter build apk`, and run
  `./gradlew --stop` afterwards to reclaim ~3 GB.

The emulator is wired to the laptop webcam (`-camera-back webcam0`), so the capture screens show a
real feed you can point at a hand.

---

## Testing on a real Android phone

**Palm is real now.** Enrol and pay with an actual palmprint — 5 captures against a plain bright
background, wrist running off the bottom edge of the frame. If a capture is refused, the app names
the fix; the backend log prints `palm ROI ok: radius=... bg_frac=...` for every accepted one, which
is what you need to recalibrate `PALM_RAD_MIN` should valid palms ever be rejected as too small.

**The iris model is integrated but not armed.** A real ResNet50 + ArcFace iris model (trained on
CASIA, 512-d) now lives at `backend/models/iris_arcface_resnet50_best.pth` and loads through
`torch_recognizer.py`; `IRIS_RECOGNIZER_BACKEND=torch` switches it on. It ships **off**
(`=demo` in `backend/.env`) because it needs two things from its input and only one is handled:
single-channel pixels, since CASIA is near-infrared (`embed()` now does this), and a crop to the iris
disc, for which there is still no localisation step. Given both, three different people separate
cleanly; given neither, unrelated images map close together and a stranger's photo matches anyone's
enrolment. The threshold is still uncalibrated. See
[Iris — integrated, not armed](#iris--integrated-not-armed).

The `stub` recognizer compares image thumbnails, which is fine for the automated tests but collapses
against a real camera — framing and lighting move too much between the enrolment shot and the till
scan, so every iris payment would come back `NO_MATCH`.

### How the fake iris model behaves

It keeps **5 fixed identity slots** and snaps every captured image onto one of them. The slot is
chosen by the image's **average brightness**:

| What you point the camera at | Slot |
|---|---|
| very dark (palm over the lens, dim room) | 0 |
| dim | 1 |
| medium | 2 |
| bright | 3 |
| very bright (ceiling light, white wall) | 4 |

Whoever enrolled into a slot is the person the till identifies. Biometrics are theatre; **the whole
pipeline behind them is the real code** — FAISS search, threshold, ambiguity rule, charge,
history — which is the part worth testing.

- `DEMO_SELECTION=content` (default) — reproducible. Enrol in a dim room, then pay in a dim room
  and you match. **Use this.**
- `DEMO_SELECTION=random` — a random identity per scan. Good for provoking `NO_MATCH`, useless for
  demoing a successful payment (with one enrolled user it fails ~4 times out of 5).

Slots are seeded deterministically, so enrolments survive a server restart. Iris and palm have
separate slot sets, so the same photo is a different person in each.

### 1. Start the backend on your network

```bash
cd backend
../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` is not optional — the default binds to loopback and the phone cannot reach it.

Find the machine's LAN address with `hostname -I` (or `ip -4 addr show`). It changes with the
network, which is why the app lets you retype it at runtime instead of needing a rebuild — see the
Server button on the sign-in screen. If the firewall is on, open the port:

```bash
sudo ufw allow 8000/tcp
```

Sanity-check from the phone's browser first: `http://<laptop-ip>:8000/health` should return JSON.
If that fails, nothing else will — check both devices are on the same Wi-Fi and that the router
does not have client isolation enabled.

### 1b. If the phone cannot reach that address

On public, café or guest Wi-Fi this will usually fail no matter what you do: those networks enable
**client isolation**, which blocks phone→laptop traffic by design. There is nothing to configure
away — the router is dropping the packets.

**Use USB instead. This is the more reliable route and it needs no network at all:**

```bash
adb devices                      # phone must appear; accept the RSA prompt on screen
adb reverse tcp:8000 tcp:8000    # phone's localhost:8000 -> this machine's port 8000
```

Now `http://localhost:8000/health` works *on the phone*, including in its browser. Run the app
with:

```bash
flutter run --dart-define=API_BASE_URL=http://localhost:8000/api/v1
```

`adb reverse` has to be re-run after every unplug/replug.

Other options: tether through the phone's own hotspot (join the laptop to it, then use the
laptop's address on that network), or use an Android emulator, where the host is always `10.0.2.2`.

### 2. Run the app on the phone

On the phone: Settings → About → tap *Build number* 7 times → Developer options → **USB debugging**.
Plug it in, accept the RSA prompt, then:

```bash
cd mobile
flutter devices                       # your phone should be listed
flutter run --dart-define=API_BASE_URL=http://<laptop-ip>:8000/api/v1
```

Cleartext HTTP is already allowed via `android/app/src/main/res/xml/network_security_config.xml`
(Android 9+ blocks it otherwise — the symptom is `CLEARTEXT COMMUNICATION NOT PERMITTED`).

### 3. Walk the demo

1. Register **Alice**. Enrol her iris **pointing at something dark** (cover the lens with your
   hand). Add a card — with `PAYMENT_PROVIDER=mock` this is one tap, no Stripe keys.
2. Sign out. Register **Bob** (the shop).
3. As Bob: *Iris payment* → key in `25.00` → scan **something dark again**.
4. Receipt shows **Alice** as the customer. Alice's *My purchases* and Bob's *My sales* both list
   it — the money came from the scanned person, not from the logged-in one.
5. Now scan **something bright** → `NO_MATCH`, and no transaction is written for anyone.
6. To see `AMBIGUOUS`: enrol two different accounts into the *same* brightness slot, then scan it.

The server log prints `image mapped to identity slot N` on every scan, which is the quickest way to
see what the camera actually picked up.

### Switching back

Delete the fake enrolments when you change recognizer — vectors from one are meaningless to
another:

```bash
rm -f backend/data/indexes/*.index
cd backend && ../.venv/bin/python -m scripts.rebuild_indexes
```

---

## Payments: mock vs Stripe test mode

Both live behind `PaymentProvider` in `app/services/payments.py`, chosen by `PAYMENT_PROVIDER`.

| | `mock` | `stripe` |
|---|---|---|
| Keys needed | none | `sk_test_` on the server, `pk_test_` in the app |
| Card entry | skipped, a visa 4242 is attached automatically | real Stripe `CardField` |
| Works offline | yes | no |

### Switching to Stripe

1. `backend/.env` → `PAYMENT_PROVIDER=stripe` and `STRIPE_SECRET_KEY=sk_test_...`, then restart.
   `/health` should report `"payment_provider":"stripe"`.
2. Rebuild the app with the matching publishable key — the app needs it to tokenise a card, and
   without it the card screen refuses rather than silently failing:

   ```bash
   flutter build apk --debug \
     --dart-define=API_BASE_URL=http://<laptop-ip>:8000/api/v1 \
     --dart-define=STRIPE_PUBLISHABLE_KEY=pk_test_...
   ```
3. **Clear any cards saved under `mock`.** They are placeholders like `pm_mock_2` and Stripe
   rejects them, so every charge fails with a confusing error until they are gone:

   ```sql
   UPDATE users SET stripe_customer_id=NULL, stripe_payment_method_id=NULL,
                    card_brand=NULL, card_last4=NULL
    WHERE stripe_customer_id LIKE 'cus_mock_%' OR stripe_payment_method_id LIKE 'pm_mock_%';
   ```

   Accounts, enrolments and history survive; each user just re-adds a card.

Going back to `mock` is only the `.env` flag plus a restart — the app does not need rebuilding,
because it asks the backend which provider is in force and skips the Stripe SDK when told `mock`.

### Test cards

`4242 4242 4242 4242` succeeds. `4000 0000 0000 0341` attaches and then fails at charge time,
which is the one worth exercising: it should surface as `402 CHARGE_DECLINED` with a `failed`
transaction row that still carries the PaymentIntent id, so the attempt is traceable in the Stripe
dashboard. Any future expiry, any CVC.

Verified against live test mode: a successful charge, and a decline recorded as
`status=failed` with `provider_payment_id=pi_...`. `tests/test_stripe_provider.py` pins that
behaviour with a fake Stripe client, so it stays covered without keys.

---

## The recognition models

Every route calls a `Recognizer` (`app/services/recognition.py`), whose entire contract is:

```python
embed(image_bytes) -> np.float32[dim]   # L2-normalised
```

The backend is chosen **per modality** (`PALM_RECOGNIZER_BACKEND`, `IRIS_RECOGNIZER_BACKEND`, both
falling back to `RECOGNIZER_BACKEND`), because the two are at different stages.

### Palmprint — real, integrated

ResNet-18 + ArcFace, 512-d, vendored as supplied in `backend/models/palm_arcface/` (`roi.py`,
`config.json`, `palm_arcface.pt`). Enabled with `PALM_RECOGNIZER_BACKEND=palm_arcface`. Needs the
**CPU** torch wheels:

```bash
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install opencv-python-headless
```

`roi.py` must not be edited — its preprocessing has to match training byte-for-byte.

**Two capture requirements, and they are not optional:**

1. **The wrist/forearm must run off the edge of the frame.** That contact is how the algorithm tells
   fingers from wrist. A hand floating inside the frame is rejected (`no_border_anchor`).
2. **Plain bright background.** The segmentation assumes the background is *brighter* than the hand.

A dark background is the dangerous case: it does not fail loudly, it segments the dark object
instead of the hand and produces a confident embedding of it. Verified on this project's own earlier
captures — taken over a laptop keyboard, they passed every quality gate and yielded embeddings of
the keyboard. Enrolment takes **5 captures, at least 3 usable**.

**Left and right palms are different identities. Never horizontally flip a capture.**

Accuracy, as measured by whoever trained it: rank-1 99.7%, TAR 98.5% @ FAR 1%, on 63 unseen
identities — but with gallery and probe from the *same capture session*. Enrolling today and paying
weeks later on another device is unmeasured and will be worse. Don't put those numbers in product
copy. There is **no liveness check**: a printed photo of a palm will likely authenticate.

### Iris — integrated, not armed

The real model is in place: ResNet50 + ArcFace trained on CASIA, at
`backend/models/iris_arcface_resnet50_best.pth`. `torch_recognizer.py` implements its exact
inference pipeline (`Resize((224,224))` → `ToTensor` → ImageNet mean/std → L2-normalise), and
reads the 512-d embedding size out of the checkpoint's own `fc` layer rather than from
`EMBEDDING_DIM`, so the two cannot drift apart. It loads with no missing or unexpected tensors and
was verified end to end through `/iris/enroll` → `/iris/verify`.

**Two input requirements, neither enforced by the request path.** Unlike palm, whose vendored ROI
step both crops and rejects, iris has no localisation step and no quality gate — it resizes whatever
it is handed to 224×224 and returns a confident, well-formed vector regardless.

1. **Single channel.** CASIA is near-infrared, so training only ever saw R=G=B tensors and chroma is
   a dimension the model has no weights for. `embed()` therefore forces one channel before expanding
   back to three. This is *provably* a no-op on single-channel input (bit-identical, pinned by
   `test_matches_the_reference_pipeline_exactly`) and it is the difference between working and not on
   colour input.
2. **Cropped to the iris disc.** Still the client's job, and still missing.

Measured on three tightly cropped irises from three different people — 3 independent impostor pairs:

| pair | colour | single-channel |
|---|---|---|
| P1 vs P2 | +0.810 | **+0.443** |
| P1 vs P3 | +0.879 | **+0.317** |
| P2 vs P3 | +0.820 | **+0.267** |
| worst impostor incl. augmentations | — | +0.530 |
| weakest augmentation self-similarity | — | +0.771 |

So it discriminates given both requirements, and neither alone suffices — an earlier sweep over 21
*uncropped, colour* captures where no two were the same iris found median impostor similarity 0.688,
with 70% above 0.60. In a 1:N matcher that is a false *accept*, i.e. charging the wrong card.

**It is still left on `demo`**, for three reasons that the table above cannot address: three
identities is three impostor pairs, not a calibration; the "genuine" column is augmentations of single
photographs, which share every pixel and so are an upper bound rather than a re-capture; and the
captures are stock photos, one watermarked across the iris. `IRIS_MATCH_THRESHOLD` has no measured
basis yet.

To arm it: crop captures to the iris disc (a detector on the client, or a localisation step in
`torch_recognizer.py`), measure with `python -m scripts.iris_diagnostics --dir <per-eye dirs>` on real
cropped captures — genuine *and* impostor — set `IRIS_MATCH_THRESHOLD` from that sweep, then set
`IRIS_RECOGNIZER_BACKEND=torch`.

One risk that single-channelling does *not* address: the greyscale of a visible-light photo is not an
NIR image. Melanin is far more opaque in visible light, so a dark iris carries much less usable
texture than the same eye under NIR — expect worse results on brown eyes than light ones, and worse
than CASIA throughout. Iris scale matters too: ~48–55 px across in the phone captures against
150–250 px in CASIA, and zoom was the augmentation the embedding tolerated worst.

### After any model change

```bash
python -m scripts.rebuild_indexes --re-embed   # re-run the model over stored images
python -m scripts.reset_modality --modality palm   # or: discard and re-enrol
```

Use `reset_modality` rather than `--re-embed` when the new model has *different capture rules* than
the old captures were taken under — re-embedding would fill the index with confident vectors of
whatever the new ROI misreads. That was the case here, so the old palm enrolments were retired.

Note what the seam did and did not buy: the embedding swap itself touched no route and no Flutter
file. But the model's *requirements* rippled outward by design — a gallery instead of one template,
quality-gate rejections as a new error class, capture guidance in the UI. A seam isolates a model;
it cannot isolate a model's preconditions.

---

## Flutter app (`mobile/`)

One app, no roles: the same account enrols its own biometrics *and* can act as a till.

```
Login / Register
Home ──┬── Register my iris      ─┐
       ├── Register my palmprint ─┤ 3 steps: capture → upload → card on file
       ├── Iris payment          ─┐
       ├── Palm payment          ─┤ 2 steps: amount keypad → scan customer
       ├── Payment card
       └── History (My purchases / My sales)
```

`widgets/capture_camera.dart` is shared by all four biometric screens — only the guide overlay and
the destination endpoint differ.

The **palm guide is open at the bottom**, with an arm channel running past the screen edge and
arrows pointing off it, because the ROI algorithm rejects a hand that touches no frame edge. A
closed centred box would coach exactly the framing that fails. Both palm preconditions (bright
background, wrist off the edge) appear in the banner on every capture. Palm enrolment steps through
"Capture N of 5" and uploads the gallery in one request; the count comes from `GET /palm/status`,
not a constant in the app.

### Setup

`android/` and `ios/` are already generated and configured:

- `AndroidManifest.xml` — `CAMERA` + `INTERNET` permissions
- `MainActivity.kt` — extends `FlutterFragmentActivity` (flutter_stripe crashes on a plain
  `FlutterActivity`)
- `styles.xml` — `Theme.MaterialComponents.*` (flutter_stripe requires it)
- `Info.plist` — `NSCameraUsageDescription`

```bash
cd mobile
flutter pub get
flutter analyze     # clean
flutter test        # 23 passing
```

### Run

```bash
flutter run --dart-define=API_BASE_URL=http://10.0.2.2:8000/api/v1
```

- Android emulator: the host machine is `10.0.2.2`, not `localhost` (this is the default).
- Physical device: use the machine's LAN IP and start uvicorn with `--host 0.0.0.0`.
- Stripe test mode also needs
  `--dart-define=STRIPE_PUBLISHABLE_KEY=pk_test_...` plus `PAYMENT_PROVIDER=stripe` and
  `STRIPE_SECRET_KEY=sk_test_...` on the server. With the default mock provider no keys are needed
  and a test card is attached automatically.

---

## Demo script

1. Register **Alice** → enrol her iris → add a card.
2. Sign out, register **Bob** (the shop).
3. As Bob: *Iris payment* → key in `25.00` → scan **Alice's** eye.
4. The receipt shows Alice as the customer. Alice's *My purchases* and Bob's *My sales* both list
   the sale.
5. Scan a stranger → `NO_MATCH`, and no transaction is written for anyone.

---

## Layout

```
backend/
  app/
    main.py config.py database.py models.py schemas.py security.py
    routes/    auth.py iris.py palm.py payment.py biometrics.py
    services/  recognition.py stub_recognizer.py torch_recognizer.py
               faiss_index.py enrollment.py identification.py payments.py
  scripts/rebuild_indexes.py
  tests/    test_match_policy.py test_payment_flow.py
  data/     app.db, indexes/, uploads/   (gitignored)
  models/   iris_model.pth, palm_model.pth  (supplied separately)
mobile/
  lib/ core/ models/ services/ state/ screens/ widgets/
```
