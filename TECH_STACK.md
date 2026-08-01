# Tech Stack

## Backend — `backend/`
- **Language / framework**: Python 3.12, FastAPI + Uvicorn (ASGI)
- **Database**: SQLite via SQLAlchemy ORM (swap-in Postgres = connection-string change)
- **Config**: pydantic-settings (`app/config.py`), env vars in `backend/.env`
- **Auth**: argon2-cffi password hashing, PyJWT bearer tokens
- **Biometric search**: FAISS (`faiss-cpu`, `IndexIDMap2(IndexFlatIP)`) — 1:N cosine similarity search, one index per modality
- **Biometric models**:
  - Palm: ResNet-18 + ArcFace (PyTorch + torchvision, CPU wheels), OpenCV (`opencv-python-headless`) for ROI extraction
  - Iris: ResNet50 + ArcFace trained on CASIA (`models/iris_arcface_resnet50_best.pth`, 512-d), integrated in `torch_recognizer.py` and verified end-to-end — but **not armed**. It needs two things the request path cannot enforce: single-channel input (CASIA is near-infrared, so `embed()` greyscales first — a no-op on NIR input, and the difference between working and not on colour) and captures cropped to the iris disc (no localisation step exists). Given both, three different people separated at 0.44/0.32/0.27; given neither, unrelated images collapse together. Three identities is not a calibration, so it runs on the brightness-bucket "demo" recognizer until a crop step and a real FAR/TAR sweep exist — see `scripts/iris_diagnostics.py`
- **Payments**: Stripe SDK (test mode) behind a `PaymentProvider` seam, with a `mock` provider for offline dev
- **Testing**: pytest + httpx (83 tests)

## Mobile app — `mobile/`
- **Framework**: Flutter (Dart ≥3.4), single app for both enrolment and till roles
- **State management**: Riverpod
- **Networking**: Dio (+ JWT interceptor)
- **Routing**: go_router
- **Secure storage**: flutter_secure_storage (JWT token)
- **Camera**: `camera` + `permission_handler` for biometric capture
- **Payments UI**: flutter_stripe (CardField, test-mode tokenisation)
- **Testing**: flutter_test (23 tests), flutter_lints

## Architecture shape
- Two seams isolate volatile parts: `Recognizer` protocol (swap biometric models per modality without touching routes/UI) and `PaymentProvider` protocol (mock ↔ Stripe).
- Backend is the single source of truth for identity; FAISS indexes are a rebuildable cache over the DB.
- Card data never touches this codebase — only Stripe customer/payment-method references are stored.

---

## Adding new functionality — e.g. a chatbot or AI agent

The existing seam pattern (`Protocol` + backend-selection-by-env-var) is the template to follow, so a new capability plugs in the same way `Recognizer` and `PaymentProvider` do:

1. **Define a seam, not a one-off integration.** Add `app/services/assistant.py` with an `Assistant` protocol (e.g. `async def reply(self, session_id: str, message: str, context: dict) -> str`), mirroring how `recognition.py` defines `Recognizer`. Keep the interface minimal and swappable.
2. **Pick a provider.** For a Claude-powered agent, use the Anthropic Python SDK (`anthropic`) with the Claude API (Messages API for a simple Q&A bot, or `client.beta.messages.tool_runner` if the assistant should call tools — e.g. "check my payment history" or "why was my scan rejected"). Add the key as `ANTHROPIC_API_KEY` in `.env`, following the same pattern as `STRIPE_SECRET_KEY`.
3. **Expose a route.** Add `app/routes/assistant.py` with `POST /api/v1/assistant/chat`, authenticated the same way as every other route (`get_current_user`), so the bot always knows which user it's talking to.
4. **Give it useful tools.** Natural first tools for this domain: look up `/payment/history`, explain a `CAPTURE_REJECTED`/`NO_MATCH`/`AMBIGUOUS` error code in plain language, or walk a user through re-enrolling a modality. Implement these as plain Python functions the tool-runner calls — reuse the existing service functions (`identification.py`, `enrollment.py`) rather than re-querying the DB directly.
5. **Add the Flutter side.** A `screens/assistant_screen.dart` + a `services/assistant_service.dart` (Dio call to the new endpoint), added to the existing Riverpod state and go_router setup — same shape as every other screen.
6. **Test it like the rest of the seam.** Pin behaviour with a fake/mock Assistant client in tests (as `test_stripe_provider.py` does for Stripe), so the suite doesn't need a live API key or network to stay green.

This keeps the chatbot/agent optional and swappable (mock ↔ real model) instead of hard-wired, consistent with how recognition and payments already work in this codebase.
