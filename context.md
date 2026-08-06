# Engineering context

This file provides the project context needed to operate and extend the prototype. It is intentionally concise; user-facing setup instructions are in [README.md](README.md).

## 1. System boundary

The project is a demonstration biometric payment terminal. The FastAPI backend owns identity, templates, payment records, and authorization. The Flutter client captures a biometric sample and drives the payment flow. A FAISS index accelerates biometric search but can always be rebuilt from the database.

## 2. Core extension points

- `backend/app/services/recognition.py` defines the recognizer contract used by palm, iris, demo, and stub implementations.
- `backend/app/services/payments.py` defines the payment-provider contract. Use `mock` by default; Stripe is test-mode only unless a separate production-security review has been completed.
- `backend/app/services/agents/` contains optional agent integrations. API keys belong in `backend/.env`, never in the repository.

## 3. Operational defaults

- SQLite is the default database and is created under `backend/data/`.
- The mock payment provider is the default and requires no external credentials.
- Palm recognition uses a multi-capture gallery. Its FAISS index is a cache, not the system of record.
- Iris recognition is deliberately configured as `demo`; see [IRIS_PLAN.md](IRIS_PLAN.md) before changing that setting.

## 4. Local development

Run the API with `cd backend && ../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000` and verify `/health` before testing a client. The phone must reach port 8000 through the LAN or through `adb reverse tcp:8000 tcp:8000`.

On memory-constrained machines, avoid building Android artifacts while an emulator is running. Build outputs, caches, captures, indexes, and local secrets are all ignored by Git.

## 5. Data handling

Biometric captures, embeddings, databases, and model checkpoints are sensitive local assets. Do not commit them. When testing a payment flow, use mock payments or Stripe test credentials only. Treat the packaged Android APK as a test artifact, not a signed production release.

## 6. Recognition safety

Recognition is an authorization decision, not merely a similarity score. Keep quality gates, threshold calibration, ambiguity checks, and multi-person evaluation in place whenever a model changes. A successful request path is not evidence of an acceptable false-accept rate.

## 7. Palm recognition

The palm pipeline crops a region of interest and applies capture-quality checks before embedding. Its threshold and gallery settings are environment-configured. Any new device, lighting condition, or model requires a fresh genuine/impostor measurement before its values are trusted.

## 8. Iris recognition

The included iris checkpoint was trained for a different capture domain than a typical visible-light phone camera. It must not be used for payment authorization without a validated visible-light capture and matching pipeline. The concise validation plan and current safety decision are in [IRIS_PLAN.md](IRIS_PLAN.md).

## 9. Testing

Run backend tests from `backend/` with `../.venv/bin/python -m pytest -q`. Run Flutter tests from `mobile/` with `flutter test`. Keep tests independent of live payment credentials, external agent APIs, and attached devices.

## 10. Rebuildable local state

The following are intentionally local and rebuildable: Python environments, Flutter and Gradle caches, test caches, application logs, FAISS indexes, and Android build output. The root `.gitignore` defines the complete list.

## 11. Before demonstrating on a phone

Confirm `/health`, ensure the phone can reach the backend, verify the current recognizer configuration, and use a non-production payment provider. Check that the active account, enrolled biometric modality, and customer being charged are all the intended ones.

## 12. Palm calibration notes

Palm thresholds and quality gates are specific to the model, capture device, lighting, and enrolled gallery. The shipped values are a starting point, not a universal security guarantee. Before relying on a new setup, collect separate genuine and impostor captures, measure false-accept and false-reject rates, then set the threshold and ambiguity margin for the intended risk level. Re-enrol whenever capture quality or the biometric model changes.
