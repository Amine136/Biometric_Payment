"""Iris module -- Objectifs 1 & 2 of the architecture report."""

from app.routes.biometrics import build_router

router = build_router("iris")
