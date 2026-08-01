"""1:N biometric identification and the match policy.

This is the safety-critical file. A false accept charges the wrong person's card, so the decision
rule is explicit, centralised and testable rather than an inline `if distance < x` in a route.

Policy:
  1. search the top-k neighbours (cosine similarity, vectors are L2-normalised)
  2. collapse the neighbours to one score per *person*: a user's score is the best of their
     enrolled captures (best-of-K, not a mean), which is what the palm model was calibrated with
  3. ACCEPT only when the best person's score >= threshold(modality)
  4. reject as AMBIGUOUS when best - runner_up < margin and the runner-up is a *different person*
     who also cleared the threshold -- two people scoring alike means neither is safe to charge
  5. otherwise NO_MATCH
  6. never, under any circumstance, fall back to the authenticated session user

Step 2 is why the neighbours are grouped by user before anything is compared. Users enrol several
captures, so the raw neighbour list is dominated by *the same person's* other captures. Comparing
raw neighbour 1 against raw neighbour 2 would measure how consistently one person scans, not
whether two people are confusable -- and since a person's own captures sit close together, every
genuine scan would be refused as AMBIGUOUS.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.models import BiometricTemplate, User
from app.services import faiss_index

logger = logging.getLogger(__name__)


class MatchOutcome(str, Enum):
    MATCHED = "MATCHED"
    NO_MATCH = "NO_MATCH"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class MatchResult:
    outcome: MatchOutcome
    user: User | None = None
    similarity: float = 0.0
    runner_up_similarity: float | None = None
    threshold: float = 0.0

    @property
    def matched(self) -> bool:
        return self.outcome is MatchOutcome.MATCHED


def identify(db: Session, modality: str, vector: np.ndarray) -> MatchResult:
    threshold = settings.match_threshold(modality)
    margin = settings.match_margin_for(modality)
    hits = faiss_index.search(modality, vector, k=settings.search_k)

    if not hits:
        logger.info("identify(%s): empty index or no neighbours", modality)
        return MatchResult(MatchOutcome.NO_MATCH, threshold=threshold)

    raw_best = hits[0][1]

    # Resolve every neighbour to its template in one query, then keep each person's best score.
    # `hits` is already sorted best-first, so the first time a user appears is their best capture.
    templates = (
        db.query(BiometricTemplate)
        .filter(
            BiometricTemplate.modality == modality,
            BiometricTemplate.faiss_id.in_([faiss_id for faiss_id, _ in hits]),
            BiometricTemplate.is_active.is_(True),
        )
        .all()
    )
    by_faiss_id = {t.faiss_id: t for t in templates}

    ranked: list[tuple[BiometricTemplate, float]] = []
    seen_users: set[int] = set()
    stale_ids: list[int] = []
    for faiss_id, score in hits:
        template = by_faiss_id.get(faiss_id)
        if template is None:
            stale_ids.append(faiss_id)
            continue
        if template.user_id in seen_users:
            continue  # a lower-scoring capture of someone already ranked
        seen_users.add(template.user_id)
        ranked.append((template, score))

    if stale_ids:
        # The index knows ids the database does not. Skipping them is the safe choice -- never
        # promote a neighbour into a match on the strength of a row that no longer exists.
        logger.error(
            "identify(%s): faiss_ids %s have no active template -- index is stale, rebuild it",
            modality, stale_ids,
        )

    if not ranked:
        return MatchResult(MatchOutcome.NO_MATCH, similarity=raw_best, threshold=threshold)

    best_template, best_score = ranked[0]
    # The runner-up is the best score belonging to a *different person*, not the next row.
    runner_up = ranked[1][1] if len(ranked) > 1 else None

    if best_score < threshold:
        logger.info(
            "identify(%s): best %.4f below threshold %.4f -> NO_MATCH",
            modality, best_score, threshold,
        )
        return MatchResult(
            MatchOutcome.NO_MATCH,
            similarity=best_score,
            runner_up_similarity=runner_up,
            threshold=threshold,
        )

    # Only a rival who also clears the threshold can make the result ambiguous. A distant
    # runner-up is not a competing identity, it is just the next person in the index.
    if runner_up is not None and runner_up >= threshold and (best_score - runner_up) < margin:
        logger.warning(
            "identify(%s): AMBIGUOUS best=%.4f (user=%s) runner_up=%.4f (user=%s) margin=%.4f",
            modality, best_score, best_template.user_id, runner_up, ranked[1][0].user_id, margin,
        )
        return MatchResult(
            MatchOutcome.AMBIGUOUS,
            similarity=best_score,
            runner_up_similarity=runner_up,
            threshold=threshold,
        )

    logger.info(
        "identify(%s): MATCHED user=%s similarity=%.4f runner_up=%s candidates=%d",
        modality, best_template.user_id, best_score,
        f"{runner_up:.4f}" if runner_up is not None else "none", len(ranked),
    )
    return MatchResult(
        MatchOutcome.MATCHED,
        user=best_template.user,
        similarity=best_score,
        runner_up_similarity=runner_up,
        threshold=threshold,
    )
