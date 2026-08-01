"""The fake recognizer used for on-phone testing.

What matters is not accuracy -- there is none -- but that the *rest* of the pipeline behaves:
slots must be stable across restarts, distinct slots must not collide, and a repeated scan must
clear the match threshold.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.config import settings
from app.services.demo_recognizer import DemoRecognizer


def flat_image(level: int, size: int = 64) -> bytes:
    """A uniform grey image; `level` sets the brightness and therefore the identity slot."""
    buffer = io.BytesIO()
    Image.fromarray(np.full((size, size), level, dtype=np.uint8), mode="L").save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


def test_same_brightness_maps_to_the_same_identity():
    recognizer = DemoRecognizer("iris", dim=256, slots=5, selection="content")

    a = recognizer.embed(flat_image(20))
    b = recognizer.embed(flat_image(24))  # slightly different image, same bucket

    # A literal, not settings.iris_match_threshold. This test is about the demo recognizer's own
    # jitter, not about match policy, and pinning it to the setting made it silently weaker when the
    # iris threshold moved 0.92 -> 0.60: a jitter regression down to 0.7 would still have passed.
    # 0.9 keeps the real bar -- comfortably above any threshold the demo backend would run under.
    assert float(a @ b) > 0.9
    assert float(a @ b) > settings.iris_match_threshold, "the phone demo would never match"


def test_different_brightness_maps_to_different_identities():
    recognizer = DemoRecognizer("iris", dim=256, slots=5, selection="content")

    dark = recognizer.embed(flat_image(10))
    bright = recognizer.embed(flat_image(240))

    assert abs(float(dark @ bright)) < 0.5  # near-orthogonal: clearly different people


def test_slots_survive_a_restart():
    """Enrolments made before a restart must still match scans made after it."""
    first = DemoRecognizer("iris", dim=256, slots=5, selection="content", jitter=0.0)
    second = DemoRecognizer("iris", dim=256, slots=5, selection="content", jitter=0.0)

    assert first.embed(flat_image(100)) == pytest.approx(second.embed(flat_image(100)))


def test_iris_and_palm_use_different_slot_sets():
    """The same photo must not be the same identity in both modalities."""
    iris = DemoRecognizer("iris", dim=256, slots=5, selection="content", jitter=0.0)
    palm = DemoRecognizer("palm", dim=256, slots=5, selection="content", jitter=0.0)

    similarity = float(iris.embed(flat_image(100)) @ palm.embed(flat_image(100)))
    assert abs(similarity) < 0.5


def test_random_selection_spreads_across_slots():
    recognizer = DemoRecognizer("iris", dim=256, slots=5, selection="random", jitter=0.0)

    vectors = [recognizer.embed(flat_image(128)) for _ in range(40)]
    distinct = {tuple(np.round(v, 4)) for v in vectors}

    # Same image every time, yet several identities come back -- that is the point of this mode.
    assert len(distinct) > 1


def test_every_vector_is_normalised():
    recognizer = DemoRecognizer("palm", dim=256, slots=5, selection="content")
    assert float(np.linalg.norm(recognizer.embed(flat_image(70)))) == pytest.approx(1.0, abs=1e-5)
