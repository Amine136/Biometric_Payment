"""Match-policy unit tests.

These bypass `embed()` and inject vectors straight into the index, so they test the accept /
NO_MATCH / AMBIGUOUS decision itself and stay valid whichever recognizer is installed -- including
after the real .pth models replace the stub.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.config import settings
from app.database import SessionLocal
from app.models import BiometricTemplate, User
from app.services import faiss_index
from app.services.identification import MatchOutcome, identify
from app.services.recognition import l2_normalize


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _unit(*, angle: float, dim: int = 256) -> np.ndarray:
    """A unit vector in the plane spanned by the first two axes; cos(angle) with the reference."""
    vector = np.zeros(dim, dtype=np.float32)
    vector[0] = np.cos(angle)
    vector[1] = np.sin(angle)
    return l2_normalize(vector)


def _enrol_gallery(db, name: str, vectors: list[np.ndarray], modality: str = "iris") -> User:
    """Create a user holding several active templates, as a real enrolment does."""
    user = User(full_name=name, email=f"{name}@example.com", password_hash="x")
    db.add(user)
    db.flush()
    for vector in vectors:
        template = BiometricTemplate(
            user_id=user.id,
            modality=modality,
            vector=vector.tobytes(),
            dim=vector.size,
            faiss_id=0,
            model_version="injected",
        )
        db.add(template)
        db.flush()
        template.faiss_id = template.id
        db.commit()
        faiss_index.add(modality, template.faiss_id, vector)
    return user


def _enrol_vector(db, name: str, vector: np.ndarray, modality: str = "iris") -> User:
    return _enrol_gallery(db, name, [vector], modality)


def test_exact_hit_is_matched(db):
    reference = _unit(angle=0.0)
    alice = _enrol_vector(db, "alice", reference)

    result = identify(db, "iris", reference)

    assert result.outcome is MatchOutcome.MATCHED
    assert result.user.id == alice.id
    assert result.similarity == pytest.approx(1.0, abs=1e-5)


def test_distant_vector_is_no_match(db):
    _enrol_vector(db, "alice", _unit(angle=0.0))

    # 60 degrees away => cosine 0.5, far below any sane threshold.
    result = identify(db, "iris", _unit(angle=np.pi / 3))

    assert result.outcome is MatchOutcome.NO_MATCH
    assert result.user is None


def test_empty_index_is_no_match(db):
    result = identify(db, "iris", _unit(angle=0.0))
    assert result.outcome is MatchOutcome.NO_MATCH


def test_two_near_identical_enrolments_are_ambiguous(db):
    """Two people whose templates sit almost on top of each other must not be charged."""
    _enrol_vector(db, "alice", _unit(angle=0.0))
    _enrol_vector(db, "bob", _unit(angle=0.001))  # cosine ~0.9999995 with alice

    result = identify(db, "iris", _unit(angle=0.0005))

    assert result.outcome is MatchOutcome.AMBIGUOUS
    assert result.user is None
    assert result.similarity - result.runner_up_similarity < settings.match_margin


def test_clear_winner_beats_the_margin_rule(db):
    """A far-away runner-up is just the next row in the index, not a competing identity."""
    _enrol_vector(db, "alice", _unit(angle=0.0))
    _enrol_vector(db, "bob", _unit(angle=np.pi / 3))

    result = identify(db, "iris", _unit(angle=0.0))

    assert result.outcome is MatchOutcome.MATCHED
    assert result.user.full_name == "alice"


def test_stale_index_entry_refuses_rather_than_guessing(db):
    """If FAISS knows an id the database does not, refuse -- never fall back to a neighbour."""
    reference = _unit(angle=0.0)
    _enrol_vector(db, "alice", reference)
    db.query(BiometricTemplate).update({BiometricTemplate.is_active: False})
    db.commit()

    result = identify(db, "iris", reference)

    assert result.outcome is MatchOutcome.NO_MATCH


def test_rebuild_index_reproduces_search_results(db):
    reference = _unit(angle=0.0)
    alice = _enrol_vector(db, "alice", reference)
    _enrol_vector(db, "bob", _unit(angle=np.pi / 3))

    before = identify(db, "iris", reference)

    faiss_index.reset("iris")
    indexed = faiss_index.rebuild_index(db, "iris")

    after = identify(db, "iris", reference)

    assert indexed == 2
    assert after.user.id == before.user.id == alice.id
    assert after.similarity == pytest.approx(before.similarity, abs=1e-6)


def test_a_users_own_other_captures_never_make_the_scan_ambiguous(db):
    """The regression that multi-capture enrolment introduces.

    A gallery's captures sit close together by construction, so a raw neighbour comparison would
    find the runner-up inside the winner's *own* gallery, within any margin, and refuse every
    genuine scan. Scores must be collapsed per person before anything is compared.
    """
    reference = _unit(angle=0.0)
    alice = _enrol_gallery(
        db, "alice", [_unit(angle=a) for a in (0.0, 0.001, 0.002, 0.003, 0.004)]
    )

    result = identify(db, "iris", reference)

    assert result.outcome is MatchOutcome.MATCHED
    assert result.user.id == alice.id
    # The only enrolled person, so there is no rival at all.
    assert result.runner_up_similarity is None


def test_a_users_score_is_the_best_of_their_gallery(db):
    """Best-of-K, not the first match found and not a mean -- how the palm model is calibrated."""
    alice = _enrol_gallery(
        db, "alice", [_unit(angle=0.9), _unit(angle=0.0), _unit(angle=0.6)]
    )

    result = identify(db, "iris", _unit(angle=0.0))

    assert result.user.id == alice.id
    assert result.similarity == pytest.approx(1.0, abs=1e-5)


def test_two_people_with_galleries_are_still_ambiguous(db):
    """Per-user grouping must not weaken the guard that matters: two *people* scoring alike."""
    _enrol_gallery(db, "alice", [_unit(angle=0.0), _unit(angle=0.001)])
    _enrol_gallery(db, "bob", [_unit(angle=0.0005), _unit(angle=0.0015)])

    result = identify(db, "iris", _unit(angle=0.0007))

    assert result.outcome is MatchOutcome.AMBIGUOUS
    assert result.user is None
    assert result.runner_up_similarity is not None


def test_a_distant_rival_with_a_gallery_still_matches(db):
    """A far-off person is not a competing identity, however many captures they hold."""
    alice = _enrol_gallery(db, "alice", [_unit(angle=0.0), _unit(angle=0.002)])
    _enrol_gallery(db, "bob", [_unit(angle=np.pi / 3), _unit(angle=np.pi / 3 + 0.001)])

    result = identify(db, "iris", _unit(angle=0.0))

    assert result.outcome is MatchOutcome.MATCHED
    assert result.user.id == alice.id


def test_stale_entries_are_skipped_not_promoted(db):
    """A retired capture must neither match nor block the live one behind it."""
    alice = _enrol_gallery(db, "alice", [_unit(angle=0.0), _unit(angle=0.02)])
    # Retire only alice's best capture, leaving the index entry behind.
    best = db.query(BiometricTemplate).order_by(BiometricTemplate.id).first()
    best.is_active = False
    db.commit()

    result = identify(db, "iris", _unit(angle=0.0))

    # Falls through to her remaining live capture rather than matching on the dead row.
    assert result.outcome is MatchOutcome.MATCHED
    assert result.user.id == alice.id
    assert result.similarity < 1.0


def test_search_k_is_large_enough_for_a_gallery_to_not_hide_rivals(db):
    """With k too small one person's gallery fills the result list and rivals become invisible."""
    assert settings.search_k > 5 * 2, (
        "search_k must exceed captures-per-user times the identities that could compete, "
        "or the ambiguity guard silently stops firing"
    )


def test_modalities_have_separate_indexes(db):
    reference = _unit(angle=0.0)
    _enrol_vector(db, "alice", reference, modality="iris")

    assert identify(db, "iris", reference).outcome is MatchOutcome.MATCHED
    assert identify(db, "palm", reference).outcome is MatchOutcome.NO_MATCH
