# Install & run — from a clean machine to a phone taking payments

Everything needed to go from a fresh clone to a phone charging a card from a palm scan. Read it in
order; each part assumes the one before it worked.

- [0. What you need](#0-what-you-need)
- [1. Clone and set up the backend](#1-clone-and-set-up-the-backend)
- [2. Run the backend](#2-run-the-backend)
- [3. Build and run the app on an emulator](#3-build-and-run-the-app-on-an-emulator)
- [4. Build the APK](#4-build-the-apk)
- [5. Install the APK on a phone](#5-install-the-apk-on-a-phone)
- [6. Connect the phone to the backend](#6-connect-the-phone-to-the-backend)
- [7. Take a payment](#7-take-a-payment)
- [Troubleshooting](#troubleshooting)

Deeper explanations of *why* each piece behaves as it does are in [README.md](README.md); this file
is the sequence of commands.

---

## 0. What you need

| | Version used here | Notes |
|---|---|---|
| Python | 3.12 | backend |
| Flutter | 3.44.7 (Dart 3.12.2) | mobile app |
| JDK | 17 | required by the Android Gradle plugin; **not** 21 |
| Android SDK | platform-tools + a platform ≥ 34 | `adb` comes from platform-tools |
| A phone | Android 9+ with a rear camera | or an emulator, see §3 |

The trained model files are **not in this repository** — they are large and licensed separately.
Without them the backend still runs, on the `demo` recogniser, and the whole payment path works;
you just cannot do real biometric matching. See [Models](#models) at the bottom.

Flutter and the JDK are commonly not on `PATH`. Everything below assumes:

```bash
export PATH="$HOME/flutter/bin:$HOME/Android/Sdk/platform-tools:$HOME/Android/Sdk/emulator:$PATH"
export JAVA_HOME="$HOME/tools/jdk-17.0.19+10"      # wherever your JDK 17 lives
export ANDROID_HOME="$HOME/Android/Sdk"
```

Check it: `flutter doctor` should report no blocking issues for the Android toolchain.

---

## 1. Clone and set up the backend

```bash
git clone https://github.com/Amine136/Biometric_Payment.git
cd Biometric_Payment

python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
```

PyTorch is deliberately **not** in `requirements.txt` — the default wheels pull ~2.5 GB of CUDA that
this project never uses. Install the CPU build, which is only needed if you have the model files:

```bash
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then create the config:

```bash
cp backend/.env.example backend/.env
```

Open `backend/.env` and set at minimum:

```ini
JWT_SECRET=<a long random string>       # python -c "import secrets; print(secrets.token_hex(32))"
PAYMENT_PROVIDER=mock                   # no Stripe keys needed; a test card is attached for you
IRIS_RECOGNIZER_BACKEND=demo
PALM_RECOGNIZER_BACKEND=demo            # palm_arcface once you have the model file
```

`backend/.env` is gitignored and must stay that way — it holds the JWT signing secret and, if you
switch providers, a Stripe secret key.

Verify the install:

```bash
cd backend && ../.venv/bin/python -m pytest -q
```

---

## 2. Run the backend

```bash
cd backend
../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` is not optional once a phone is involved: the default binds loopback only and
nothing outside the machine can reach it.

Leave this terminal running. Check it:

```bash
curl http://localhost:8000/health
```

API docs: <http://localhost:8000/docs>

The database is created on first start at `backend/data/app.db` (gitignored). It begins empty —
you register accounts from the app.

---

## 3. Build and run the app on an emulator

The fastest way to see the whole thing work, and it needs no phone:

```bash
./run-demo.sh
```

That starts the backend if it is not up, boots the `biopay` AVD, establishes the adb tunnel and
launches the app. To do it by hand:

```bash
emulator -avd biopay -camera-back webcam0 &        # webcam gives the capture screens a real feed
adb reverse tcp:8000 tcp:8000                      # phone's localhost:8000 -> your port 8000
cd mobile
flutter run --dart-define=API_BASE_URL=http://localhost:8000/api/v1
```

Two things specific to this setup, both explained in the README:

- **`adb reverse` does not survive an emulator restart.** Re-run it after every boot, or requests
  will fail before they ever reach uvicorn.
- **Do not build while the emulator runs** on a machine with ≤8 GB of RAM. The OOM killer picks the
  emulator. Stop it first, and run `cd mobile/android && ./gradlew --stop` after a build.

---

## 4. Build the APK

Stop the emulator first (see above), then:

```bash
cd mobile
flutter pub get
flutter build apk --debug
```

The APK lands at `mobile/build/app/outputs/flutter-apk/app-debug.apk`.

**Bake in the server address if you know it.** The app can be pointed anywhere at runtime from the
sign-in screen (§6), so this is only a default:

```bash
flutter build apk --debug \
  --dart-define=API_BASE_URL=http://<laptop-ip>:8000/api/v1
```

For the USB route in §6, build against `localhost` instead:

```bash
flutter build apk --debug \
  --dart-define=API_BASE_URL=http://localhost:8000/api/v1
```

Stripe test mode additionally needs `--dart-define=STRIPE_PUBLISHABLE_KEY=pk_test_...`, and the
server needs `PAYMENT_PROVIDER=stripe` with a matching `sk_test_`. With the default `mock` provider
no keys are involved.

`--debug` is deliberate: it is the build every phone test in this project has actually run on. It
is large (~200 MB) and slower, and it surfaces Dart errors on screen instead of swallowing them.
`--release` produces a far smaller, faster APK and takes the same `--dart-define` flags, but **it
has never been built here** — R8 minification plus `flutter_stripe` is a known place release builds
break, so treat the first one as something to verify rather than assume.

---

## 5. Install the APK on a phone

On the phone, enable developer mode once:

**Settings → About phone → tap *Build number* seven times → back → Developer options → turn on USB
debugging.**

Plug it in with a **data** cable (charge-only cables will not enumerate), and accept the RSA prompt
that appears on the phone's screen.

Paths below are from the **repository root**, so `cd ..` first if you are still in `mobile/`.

```bash
adb devices        # the phone must appear as "device", not "unauthorized"
adb install -r mobile/build/app/outputs/flutter-apk/app-debug.apk
```

`-r` reinstalls over an existing copy, keeping its data. If the package was signed with a different
key, uninstall first: `adb uninstall com.example.biometric_payment`.

**Without a cable:** copy the APK to the phone (email, USB storage, `adb push`, a share link) and
open it from the file manager. Android will ask you to allow installs from that app — this is a
debug-signed APK, not Play-signed, so the "unknown source" warning is expected. `flutter run` also
builds and installs in one step if the phone is already attached.

---

## 6. Connect the phone to the backend

The phone has to reach the machine's port 8000. There are two ways; try Wi-Fi first, fall back to
USB.

### Option A — same Wi-Fi (no cable)

Both devices on the **same network**. Mobile data will never work — the backend is on a private
address that only exists on the LAN.

1. Find the machine's address:

   ```bash
   hostname -I          # e.g. 192.168.1.101 — the first one is usually right
   ```

   Not what a "what is my IP" site shows; that is your router's public address.

2. Open the port if a firewall is running:

   ```bash
   sudo ufw allow 8000/tcp
   ```

3. **Test from the phone's browser before touching the app:** `http://<laptop-ip>:8000/health`.
   JSON means the network path is good. Nothing means it is blocked, and no app setting will fix
   that — go to Option B.

4. In the app, on the sign-in screen: tap **Server** → type just the address (`192.168.1.101`; port
   and path are filled in) → **Test** → expect *Connected — recogniser: …* → **Save**.

   Only needed once, or after joining a different network. The address is remembered, so the IP
   changing does not mean rebuilding the app.

### Option B — USB cable (works with no network at all)

More reliable, and the answer on café, guest or corporate Wi-Fi, which usually enables **client
isolation** — the router drops phone→laptop traffic by design and nothing you configure will change
that.

```bash
adb reverse tcp:8000 tcp:8000
```

The phone's own `localhost:8000` now tunnels to the machine's port 8000, over the cable. Confirm in
the phone's browser: `http://localhost:8000/health`.

Then point the app at `localhost` — either build with
`--dart-define=API_BASE_URL=http://localhost:8000/api/v1`, or set it at runtime under **Server**.

`adb reverse` has to be re-run after every unplug, reboot or `adb kill-server`.

Cleartext HTTP over both routes is already permitted by
`mobile/android/app/src/main/res/xml/network_security_config.xml`; without it Android 9+ blocks the
requests with `CLEARTEXT COMMUNICATION NOT PERMITTED`.

---

## 7. Take a payment

The app is one app with no roles — every account can enrol its own biometrics and act as a till.

1. **Register a customer** (say Alice). *Register my palmprint* → 5 captures → *Payment card* → add
   a card (one tap under the `mock` provider).
2. **Sign out. Register a seller** (say Bob).
3. As Bob: *Palm payment* → key in `25.00` → scan **Alice's** palm → *Charge*.
4. The receipt names **Alice**. Bob's *My sales* and Alice's *My purchases* both show the same
   transaction — the money came from the scanned person, not the signed-in one. That is the entire
   point of the system.
5. Scan a stranger → `NO_MATCH`, and no transaction is written for anybody.

Palm capture rules, which are enforced and will reject you otherwise: **plain bright background**,
and let the **wrist run off the bottom edge** of the frame. Left and right palms are different
identities.

`tail -f backend/server.log` (or the uvicorn terminal) shows what each scan was actually understood
as — the quickest debugging tool there is.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| App shows a connection error | backend not reachable | Open `http://<addr>:8000/health` in the phone's browser. Nothing → network problem (§6). JSON → the app's saved address is wrong; fix under **Server**. |
| Worked yesterday, not today | the LAN IP changed | `hostname -I`, update under **Server**. |
| Worked before unplugging | `adb reverse` is gone | Re-run `adb reverse tcp:8000 tcp:8000`. |
| Request never appears in the uvicorn log | it never arrived | Tunnel or network, not the app. |
| `adb devices` shows *unauthorized* | RSA prompt not accepted | Unlock the phone, replug, tap *Allow*. |
| `adb devices` shows nothing | charge-only cable, or USB debugging off | Swap the cable; re-check developer options. |
| `INSTALL_FAILED_UPDATE_INCOMPATIBLE` | different signing key | `adb uninstall com.example.biometric_payment`, then install again. |
| `CLEARTEXT COMMUNICATION NOT PERMITTED` | HTTP blocked | The network security config is already in place — confirm you are running a build from this repo. |
| Emulator dies mid-build | out of RAM | Never build with the emulator running; `./gradlew --stop` afterwards. |
| Every palm scan → `CAPTURE_REJECTED` | capture technique | Bright plain background, wrist off the bottom edge. The error names the specific reason. |
| Genuine scan → `NO_MATCH` | recogniser changed since enrolment | Vectors from one model mean nothing to another: `python -m scripts.reset_modality --modality palm` and re-enrol. |
| Charge fails with `No such PaymentMethod: pm_mock_…` | cards saved under `mock`, now on Stripe | Clear the mock card references — see *Switching to Stripe* in the README. |

---

## Models

`backend/models/` is gitignored: the checkpoints are ~95 MB (iris) and ~46 MB (palm), and both come
with licence terms of their own — the iris model is trained on CASIA, the palm model was supplied by
a third party. Obtain them separately and drop them in:

```
backend/models/iris_arcface_resnet50_best.pth
backend/models/palm_arcface/palm_arcface.pt        # alongside its config.json and roi.py
```

Then set `PALM_RECOGNIZER_BACKEND=palm_arcface` in `backend/.env` and restart.

Without them, leave both backends on `demo`. The demo recogniser maps an image to one of five
identity slots by average brightness — enrol under one lighting condition and pay under the same one
and it matches. Every other part of the pipeline (FAISS search, thresholds, the ambiguity rule, the
charge, the history) is the real code.

The iris model ships **off** even when present: it has no iris-disc localisation step and no
calibrated threshold yet. See *Iris — integrated, not armed* in the README before switching it on.
