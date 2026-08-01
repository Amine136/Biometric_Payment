"""Router factory shared by the iris and palm modules.

The architecture report presents iris and palmprint as two independent modules, and they stay
separate files with separate URL prefixes and tags. Their logic is identical up to the modality
string, so it is written once here rather than copy-pasted -- a divergence between the two match
paths would be a security bug waiting to happen.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import User
from app.schemas import (
    CaptureCheckOut,
    EnrollOut,
    EnrollStatusOut,
    IdentifiedUser,
    RejectedCaptureOut,
    VerifyOut,
)
from app.security import get_current_user
from app.services import enrollment, faiss_index
from app.services.enrollment import InsufficientCaptures
from app.services.identification import identify
from app.services.recognition import CaptureRejected, RecognitionError, get_recognizer

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 10 * 1024 * 1024


async def _read_image(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            {"code": "EMPTY_IMAGE", "message": "Empty image upload"},
        )
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            {"code": "IMAGE_TOO_LARGE", "message": "Image too large"},
        )
    return data


def capture_rejected_http(exc: CaptureRejected) -> HTTPException:
    """Turn a quality-gate rejection into the {code, message} envelope the app branches on.

    The reason travels as its own field rather than being folded into the message, so the app can
    map it to specific retry guidance. Before this, capture failures were raised as a bare string
    and `data['detail']['code']` on the client was undefined for them.
    """
    return HTTPException(
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        {
            "code": "CAPTURE_REJECTED",
            "reason": exc.reason,
            "message": exc.message,
            **({"info": exc.info} if exc.info else {}),
        },
    )


def build_router(modality: str) -> APIRouter:
    router = APIRouter(prefix=f"/{modality}", tags=[modality])

    @router.post("/enroll", response_model=EnrollOut, status_code=status.HTTP_201_CREATED)
    async def enroll(
        images: list[UploadFile] | None = File(default=None),
        image: UploadFile | None = File(default=None),
        current: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> EnrollOut:
        """Enrol the **authenticated** user from one or more captures.

        Accepts repeated `images` fields (the palm gallery) or a single `image` (iris, and any
        existing client). Re-enrolling replaces the whole previous gallery. Palm expects five
        captures with at least three usable; iris is single-capture. Sending fewer than the
        modality's minimum fails without writing anything -- a short gallery would quietly lower
        this person's match rate at the till rather than fail loudly here.
        """
        uploads = [*(images or []), *([image] if image is not None else [])]
        if not uploads:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                {
                    "code": "NO_IMAGES",
                    "message": "Send at least one capture as 'images' (repeatable) or 'image'.",
                },
            )

        # Bounded before embedding, not after: every upload is pushed through the model to find out
        # whether it is usable, so an unbounded batch is an unbounded amount of inference bought
        # with one request. Generous enough that a client retrying a couple of extra captures is
        # fine.
        max_uploads = settings.enroll_captures(modality) * 2
        if len(uploads) > max_uploads:
            raise HTTPException(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                {
                    "code": "TOO_MANY_CAPTURES",
                    "message": f"Send at most {max_uploads} captures for {modality}.",
                },
            )

        captures: list[tuple[bytes, str | None]] = []
        for upload in uploads:
            captures.append((await _read_image(upload), upload.filename))

        try:
            templates, rejected = enrollment.enroll(db, current, modality, captures)
        except InsufficientCaptures as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                {
                    "code": "INSUFFICIENT_CAPTURES",
                    "message": (
                        f"Only {exc.usable} of {len(captures)} captures were usable; "
                        f"{exc.required} needed. Nothing was saved."
                    ),
                    "usable": exc.usable,
                    "required": exc.required,
                    "rejected": [
                        {"index": r.index, "reason": r.reason, "message": r.message}
                        for r in exc.rejected
                    ],
                },
            ) from exc
        except CaptureRejected as exc:
            raise capture_rejected_http(exc) from exc
        except RecognitionError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                {"code": "UNREADABLE_IMAGE", "message": str(exc)},
            ) from exc

        newest = templates[-1]
        return EnrollOut(
            modality=modality,
            template_id=newest.id,
            template_ids=[t.id for t in templates],
            gallery_size=len(templates),
            submitted=len(captures),
            rejected=[
                RejectedCaptureOut(index=r.index, reason=r.reason, message=r.message)
                for r in rejected
            ],
            model_version=newest.model_version,
            dim=newest.dim,
            enrolled_at=newest.created_at,
            index_size=faiss_index.size(modality),
        )

    @router.get("/status", response_model=EnrollStatusOut)
    def enroll_status(
        current: User = Depends(get_current_user), db: Session = Depends(get_db)
    ) -> EnrollStatusOut:
        templates = enrollment.active_templates(db, current.id, modality)
        newest = templates[0] if templates else None
        return EnrollStatusOut(
            modality=modality,
            enrolled=bool(templates),
            gallery_size=len(templates),
            expected_captures=settings.enroll_captures(modality),
            min_usable_captures=settings.min_usable_captures(modality),
            enrolled_at=newest.created_at if newest else None,
            model_version=newest.model_version if newest else None,
        )

    @router.post("/check", response_model=CaptureCheckOut)
    async def check_capture(
        image: UploadFile = File(...),
        _current: User = Depends(get_current_user),
    ) -> CaptureCheckOut:
        """Run one capture through the quality gates and store nothing.

        Exists so the app can refuse a bad capture *at the moment it is taken*, instead of
        collecting five blind and reporting the failures afterwards -- by which point the user
        cannot see what they did wrong and has to retake the whole set.

        Deliberately runs the real `embed()` rather than the gates alone: the gates live behind
        the recognizer seam, and a separate "just the gates" path would be a second implementation
        free to disagree with the one that decides whether enrolment succeeds. The embedding is
        computed and thrown away, which costs ~130ms and keeps the two answers identical by
        construction.

        Nothing is written -- no template, no file, no index entry.
        """
        data = await _read_image(image)
        recognizer = get_recognizer(modality)
        try:
            recognizer.embed(data)
        except CaptureRejected as exc:
            logger.info("check(%s): rejected %s %s", modality, exc.reason, exc.info)
            raise capture_rejected_http(exc) from exc
        except RecognitionError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                {"code": "CAPTURE_UNUSABLE", "message": str(exc)},
            ) from exc
        return CaptureCheckOut(modality=modality, ok=True)

    @router.delete("/enroll", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
    def revoke(
        current: User = Depends(get_current_user), db: Session = Depends(get_db)
    ) -> Response:
        if not enrollment.revoke(db, current, modality):
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No active {modality} enrolment")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post("/verify", response_model=VerifyOut)
    async def verify(
        image: UploadFile = File(...),
        _current: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> VerifyOut:
        """Identify whoever is in the image.

        The authenticated user is required (the app is gated) but plays **no part** in the
        result: this is a 1:N search and it returns whoever the biometric points to.
        """
        data = await _read_image(image)
        try:
            vector = enrollment.embed_image(modality, data)
        except CaptureRejected as exc:
            raise capture_rejected_http(exc) from exc
        except RecognitionError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                {"code": "UNREADABLE_IMAGE", "message": str(exc)},
            ) from exc

        result = identify(db, modality, vector)
        return VerifyOut(
            outcome=result.outcome.value,
            matched=result.matched,
            user=(
                IdentifiedUser(
                    id=result.user.id,
                    full_name=result.user.full_name,
                    has_payment_method=result.user.has_payment_method,
                )
                if result.user
                else None
            ),
            similarity=result.similarity,
            threshold=result.threshold,
            runner_up_similarity=result.runner_up_similarity,
        )

    return router
