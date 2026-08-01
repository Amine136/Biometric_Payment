"""Palmprint module -- Objectifs 3 & 4 of the architecture report."""

from app.routes.biometrics import build_router

router = build_router("palm")
