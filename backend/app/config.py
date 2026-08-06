"""Central configuration. Everything tunable lives here, nothing is hardcoded downstream.

The recognizer backend, embedding dimension and match thresholds are all settings because the
real models are supplied later: swapping them must not require touching routes or services.
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent

# Overridable so the test suite can opt out of the developer's .env entirely. Without this, tests
# silently inherit local tuning -- a threshold edited in .env could turn a suite green or red with
# no code change, which is the opposite of what these tests are for.
ENV_FILE = os.environ.get("ENV_FILE", str(BACKEND_DIR / ".env"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Biometric Payment API"
    api_prefix: str = "/api/v1"
    cors_origins: str = "*"

    # --- storage -------------------------------------------------------------
    data_dir: Path = BACKEND_DIR / "data"
    database_url: str = ""  # defaults to sqlite in data_dir, see below

    # --- auth ----------------------------------------------------------------
    jwt_secret: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7

    # --- recognition ---------------------------------------------------------
    # "stub"         -> content-based thumbnail embedding, no ML dependencies required
    # "demo"         -> fake: snaps every scan onto one of N fixed identities (phone testing only)
    # "palm_arcface" -> the real ResNet-18 + ArcFace palmprint model (palm only, dim 512)
    # "torch"        -> the real ResNet50 + ArcFace iris model, from a .pth checkpoint (dim 512)
    #
    # The backend is per modality, because the two models arrived separately and are calibrated
    # separately. The per-modality settings fall back to `recognizer_backend` when left empty.
    recognizer_backend: str = "stub"
    iris_recognizer_backend: str = ""
    palm_recognizer_backend: str = ""
    demo_slots: int = 5
    demo_selection: str = "content"  # "content" (reproducible) | "random"
    # Only applies to the stub/demo backends. Each real model's dimension comes from the model
    # itself -- palm from its config.json, iris from its checkpoint's embedding layer -- never from
    # here, so the two cannot drift apart.
    embedding_dim: int = 256
    iris_model_path: Path = BACKEND_DIR / "models" / "iris_arcface_resnet50_best.pth"
    palm_model_path: Path = BACKEND_DIR / "models" / "palm_model.pth"
    torch_device: str = "cpu"

    # --- enrolment gallery size ----------------------------------------------
    # The palm model is calibrated for a five-capture gallery scored best-of-K, with at least
    # three usable (`gallery_k` in its config.json). The iris model package supplies no equivalent
    # figure, so iris stays single-capture rather than guessing at a gallery size.
    palm_enroll_captures: int = 5
    palm_min_usable_captures: int = 3
    iris_enroll_captures: int = 1
    iris_min_usable_captures: int = 1

    # The vendored palmprint package: roi.py + config.json + palm_arcface.pt, used as supplied.
    palm_package_dir: Path = BACKEND_DIR / "models" / "palm_arcface"
    # Minimum palm radius in the ROI's internal 400px-wide frame. 0 = use the package's own value
    # (34.65). Raise it only after measuring against a real camera -- see context.md.
    palm_rad_min: float = 0.0

    # --- iris localisation + quality gates -----------------------------------
    # See app/services/iris_roi.py. Without this the torch backend embeds the whole selfie and
    # matches face and room instead of iris -- measured, not theorised: blacking out the iris disc
    # moved a genuine similarity from 0.6564 to 0.6573, and blacking out the whole eye still gave
    # 0.6061 against the 0.60 threshold below.
    #
    # EVERY NUMBER HERE IS CALIBRATED ON TWO CAPTURES OF ONE EYE IN ONE SESSION. The palm gates
    # above record what that costs -- tuned on the captures that happened to be kept, they produced
    # a wave of false rejects because real captures cluster on the boundary. So these sit well below
    # what the sample showed, and IRIS_PLAN.md step 1 is what replaces them.
    iris_roi_enabled: bool = True
    # Half-width of the centred search box, as a fraction of image width. The capture guide centres
    # its reticle and both sample captures put the iris within 25 px of frame centre; searching the
    # whole frame invites false positives on nostrils and ears.
    iris_search_frac: float = 0.35
    # Hough radius bounds as a fraction of image width. The upper bound must cover what the capture
    # guide COACHES, not just what the samples happened to show. `_GuidePainter` in
    # capture_camera.dart draws its inner ring -- "roughly where the iris itself should sit" -- at
    # 0.28 * 0.55 = 0.154 of width, so a user who complies produces a radius near 110 px at 720 wide.
    # An earlier 0.130 ceiling here would have left exactly that capture undetected, which is the
    # palm mistake repeating: capture_camera.dart already records a guide that coached the framing
    # its own gate rejected. The samples' 0.0639 (46 px) sits near the bottom of this window because
    # they did not follow the guide.
    iris_min_radius_frac: float = 0.035
    iris_max_radius_frac: float = 0.200
    # The security gate, in absolute pixels. Below this the disc is too small to carry texture, and
    # since the crop is then upscaled to 224x224 the model sees smooth interpolated mush -- a
    # confident embedding of nothing in particular, which is the direction that produces false
    # accepts. Samples were 46 px, so this rejects roughly half that.
    iris_min_radius_px: int = 24
    # Mean brightness inside the disc over the surrounding annulus. The iris is the dark disc;
    # latching onto skin or a specular highlight gives a ratio near or above 1.0. Samples measured
    # 0.562 and 0.509 -- both dark brown. Set loose on purpose: a blue or grey iris is legitimately
    # much brighter, and this gate exists to catch "that is not an eye", not to decide eye colour.
    iris_max_darkness_ratio: float = 0.85
    # Laplacian variance over the crop. Samples measured 29.4 and 22.8; palm captures reach 36.
    # Set far below both, because this is one person on one evening and a blur floor tuned to that
    # rejects legitimate captures from anyone else.
    iris_min_focus: float = 8.0

    # --- "is this actually a hand?" gates ------------------------------------
    # The package's own gates (radius, bg_frac, border anchor) all pass happily when the
    # segmentation latched onto a dark object instead of the hand: a keyboard or a patterned rug
    # yields a plausible radius and a confident embedding of furniture. These two gates test the
    # shape itself rather than its dimensions.
    #
    # Calibrated on 21 verified non-palm captures plus 24 genuine ones (7 checked by eye, 17
    # observed live through the app), all from one person on 2026-07-25. The current settings catch
    # 19 of 21 bad captures and reject none of the 24 genuine ones.
    #
    # The first version of these gates was tuned on the 7 eyeballed palms alone and shipped with no
    # margin: it put the valley floor at exactly the lowest genuine value. Live use immediately
    # produced a wave of false rejects, because real captures cluster right on the boundary. The
    # numbers below are the retune, and the lesson generalises -- a gate calibrated on the captures
    # you happened to keep is calibrated on the good ones.
    #
    # Deep convexity defects in the hand outline, i.e. the valleys between spread fingers. Genuine
    # captures ran 2-6, with 8 of 17 live ones sitting at exactly 3, which is why the floor is 2.
    palm_min_finger_valleys: int = 2
    # Where the inscribed circle landed along the hand span (0.0 = fingertips, 1.0 = wrist end).
    # A palm centre sits at 0.42-0.66; above this the ROI found the forearm and the "palm" crop is
    # really a wrist crease. Genuine captures reached 0.656, forearm crops started at 0.79.
    palm_max_palm_pos: float = 0.75
    # Mean brightness of the selected shape over mean brightness of the rest of the frame. Catches
    # the segmentation locking onto a dark object: keyboards measured 0.20-0.26 and rugs 0.38-0.65,
    # against 0.66-0.82 for real skin on a bright background.
    #
    # Deliberately set well below the observed skin range rather than just under it. This gate
    # exists to catch furniture, not to decide what a hand looks like: the calibration skin here is
    # one person's, and a darker palm photographed on white paper legitimately produces a lower
    # ratio. 0.40 keeps every keyboard case while leaving 0.26 of headroom for skin this sample
    # never saw. Raise it only with captures from more than one person in hand.
    palm_min_contrast_ratio: float = 0.40

    # --- match policy --------------------------------------------------------
    # Vectors are L2-normalised, so similarity is cosine in [-1, 1].
    #
    # palm: 0.372 is the model's calibrated FAR 1% / TAR 98.5% operating point, measured on
    # identities held out of training. The package also ships 0.516 for FAR 0.1% / TAR 94.9% --
    # ten times fewer false accepts for roughly one rescan in twenty. FAR 1% means about one
    # impostor in a hundred is accepted, and here an accepted impostor charges the wrong person's
    # card, so 0.516 is the setting to move to before this is more than a demo.
    #
    # iris: 0.60 is PROVISIONAL AND UNCALIBRATED -- a judgement call, not a measurement. Unlike the
    # palm package, the iris checkpoint ships no threshold and no genuine/impostor distributions,
    # and there are no held-out iris pairs here to measure one from. It replaces an 0.92 that was
    # tuned for the *fake* recognizer, where near-duplicate vectors made any high value work; 0.92
    # against a real ArcFace embedding would reject essentially every genuine match.
    #
    # 0.60 sits in the conservative half of the band a 512-d ArcFace model normally operates in,
    # erring towards false rejects over false accepts for the reason spelled out for palm above: an
    # accepted impostor charges the wrong person's card.
    #
    # It was chosen before any measurement, and it remains UNCALIBRATED. What the measurements in
    # scripts/iris_diagnostics.py established is that the threshold was never the first problem: the
    # model needs single-channel input (CASIA is near-infrared -- torch_recognizer.embed() now handles
    # this) AND a crop to the iris disc (still absent). Given both, three different people separated
    # at 0.44/0.32/0.27 with a worst case of 0.53, so 0.60 is at least in the right region. Given
    # neither, unrelated images collapsed together and no value here rescued them.
    #
    # Do not mistake "in the right region" for calibrated. That sample was three identities, i.e.
    # three independent impostor pairs, and its genuine side was augmentations of single photographs
    # rather than re-captures. Once a crop step exists, calibrate properly: genuine and impostor pairs
    # from identities held out of training, then take the FAR 0.1% point.
    iris_match_threshold: float = 0.60
    palm_match_threshold: float = 0.372
    # A hit is rejected as ambiguous when the best *other person* is this close to the winner.
    # These are absolute cosine gaps, so a margin has to suit its threshold's scale. `match_margin`
    # is the iris one, and it was 0.02 against the old 0.92 placeholder threshold; carrying that
    # same 0.02 down to an 0.60 threshold would have quietly loosened the guard by more than half in
    # relative terms, so it moves to 0.05 -- the same proportion palm uses next to its 0.372.
    # Like both thresholds, a judgement call rather than a measurement: calibrate it from the real
    # genuine/impostor distributions alongside them.
    match_margin: float = 0.05
    palm_match_margin: float = 0.05
    # Must comfortably exceed (templates per user x plausible competing identities): a single user
    # enrolled with 5 captures would otherwise fill the whole result list and hide every rival, so
    # the ambiguity guard would never fire. IndexFlatIP is exact brute force, so this is cheap.
    search_k: int = 50

    # --- payments ------------------------------------------------------------
    payment_provider: str = "mock"  # "mock" | "stripe"
    stripe_secret_key: str = ""
    default_currency: str = "eur"

    # --- AI Agents -----------------------------------------------------------
    gemini_api_key: str = ""
    tavily_api_key: str = ""
    virustotal_api_key: str = ""
    agents_models_dir: Path = BACKEND_DIR / "models" / "agents"
    agents_knowledge_dir: Path = BACKEND_DIR / "data" / "knowledge"
    agents_faiss_dir: Path = BACKEND_DIR / "data" / "faiss_db"


    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.data_dir / 'app.db'}"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    def model_path(self, modality: str) -> Path:
        return self.iris_model_path if modality == "iris" else self.palm_model_path

    def backend_for(self, modality: str) -> str:
        """The recognizer backend for one modality, falling back to the global default."""
        override = self.iris_recognizer_backend if modality == "iris" else self.palm_recognizer_backend
        return (override or self.recognizer_backend).lower()

    def match_threshold(self, modality: str) -> float:
        return self.iris_match_threshold if modality == "iris" else self.palm_match_threshold

    def match_margin_for(self, modality: str) -> float:
        return self.match_margin if modality == "iris" else self.palm_match_margin

    def enroll_captures(self, modality: str) -> int:
        return self.iris_enroll_captures if modality == "iris" else self.palm_enroll_captures

    def min_usable_captures(self, modality: str) -> int:
        return (
            self.iris_min_usable_captures if modality == "iris" else self.palm_min_usable_captures
        )

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.index_dir, self.upload_dir):
            path.mkdir(parents=True, exist_ok=True)
        for modality in ("iris", "palm"):
            (self.upload_dir / modality).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
