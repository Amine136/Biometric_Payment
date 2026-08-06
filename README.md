# Biometric Payment

A proof-of-concept payment terminal that identifies a customer from a palmprint or iris capture before creating a payment. It consists of a FastAPI backend and a Flutter Android/iOS client.

> **Security status:** this is a prototype for controlled demos and research, not a production payment system. Palm recognition is the supported biometric path. Iris recognition must remain in `demo` mode until it has been validated with a suitable camera and a calibrated, visible-light recognition pipeline. See [IRIS_PLAN.md](IRIS_PLAN.md).

## What it does

- Registers users, authenticates them with JWTs, and stores payment history.
- Enrols and identifies biometric templates through a swappable recognizer interface.
- Supports palmprint recognition with quality gates and a FAISS similarity index.
- Provides mock payments for offline development and Stripe test-mode payments when configured.
- Includes a Flutter terminal for enrolment, sign-in, biometric capture, and payment history.
- Includes optional payment/security research agents behind environment-based API keys.

## Repository layout

| Path | Purpose |
| --- | --- |
| `backend/` | FastAPI application, biometric services, database models, scripts, and tests. |
| `mobile/` | Flutter application for the payment terminal. |
| `agents/` | Stand-alone research-agent implementations and the retained source notebook. |
| `apks/` | Packaged Android build asset. |
| `run-demo.sh` | Starts the local demo environment when its device prerequisites are available. |

## Quick start

### 1. Set up the backend

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
cd backend && ../.venv/bin/python -m pytest -q
```

The default configuration uses SQLite, the mock payment provider, and demo iris recognition. Keep real secrets only in `backend/.env`; it is intentionally ignored by Git.

### 2. Start the API

```bash
cd backend
../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Verify it at `http://localhost:8000/health`. Interactive API documentation is at `http://localhost:8000/docs`.

### 3. Run the mobile client

With Flutter and an emulator/device available:

```bash
cd mobile
flutter pub get
flutter run --dart-define=API_BASE_URL=http://localhost:8000/api/v1
```

For a physical phone, use the machine's LAN address instead of `localhost`, or run `adb reverse tcp:8000 tcp:8000` while connected by USB. The server address can also be changed from the sign-in screen.

To create a debug APK:

```bash
cd mobile
flutter build apk --debug
```

The resulting APK is at `mobile/build/app/outputs/flutter-apk/app-debug.apk`.

## Configuration

Copy `backend/.env.example` to `backend/.env` and adjust only what is needed.

- `PAYMENT_PROVIDER=mock` is the safe default. `stripe` requires matching Stripe test keys on both backend and client.
- `PALM_RECOGNIZER_BACKEND=palm_arcface` requires the palm model package under `backend/models/palm_arcface/`.
- `IRIS_RECOGNIZER_BACKEND=demo` is the safe default. Do not enable the torch iris recognizer for payment decisions without a measured validation and threshold calibration.
- Model checkpoints, databases, captures, indexes, and secrets are intentionally excluded from Git.

## Development checks

```bash
# Backend
cd backend && ../.venv/bin/python -m pytest -q

# Mobile
cd mobile && flutter test
```

The backend test suite uses local fakes and should not need payment credentials or a physical device.

## Design notes

- The backend is the source of truth for users, biometric templates, and payments; FAISS indexes are rebuildable search caches.
- The `Recognizer` abstraction keeps biometric modalities interchangeable. The `PaymentProvider` abstraction isolates mock and Stripe implementations.
- Card details are handled by Stripe; the application stores only provider references.

## Additional documentation

- [context.md](context.md) — architecture, operating guidance, and palm-recognition calibration notes.
- [IRIS_PLAN.md](IRIS_PLAN.md) — iris-recognition safety status and the validation route required before it can be enabled.
