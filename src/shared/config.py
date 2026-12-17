"""
Central configuration for the blink-detection pipeline.

All paths and settings live here so the rest of the code never hardcodes them.
Each config class is a frozen Pydantic BaseSettings model:
  - fields are validated at construction time,
  - fields can be overridden via environment variables (prefix ``BLINK_``),
  - instances are immutable; use ``model_copy(update={...})`` for variants.

The research videos and the BORIS export live outside the repository (on the
Mac, an external drive or a home server), so their locations come from
environment variables, e.g.:

  BLINK_VIDEO_DIR=/Volumes/apes/videos \
  BLINK_ANNOTATION_FILE=/Volumes/apes/boris_export.xlsx \
  python -m src.data.inspect
"""

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Paths inside the repository ───────────────────────────────────────────────


def _find_repo_root() -> Path:
    """
    Resolve the repository root explicitly.

    This module lives at <root>/src/shared/config.py, so the root is two
    parents up. It is anchored on a marker file (pytest.ini) rather than
    assumed, because every output path hangs off it: a silently wrong root
    would write datasets and checkpoints into the wrong tree. BLINK_ROOT
    overrides it for unusual layouts (e.g. a copy on a server).
    """
    env_root = os.environ.get("BLINK_ROOT")
    if env_root:
        return Path(env_root).resolve()

    root = Path(__file__).resolve().parents[2]
    if not (root / "pytest.ini").exists():
        raise RuntimeError(
            f"Could not locate the repo root (looked at {root}, which has no "
            "pytest.ini). Set BLINK_ROOT to the repository root."
        )
    return root


ROOT = _find_repo_root()
DATA_DIR = ROOT / "data"                 # derived data (frames, crops); gitignored
MODEL_DIR = ROOT / "outputs" / "models"  # checkpoints; gitignored
RUN_DIR = ROOT / "outputs" / "runs"      # per-run metrics and plots; gitignored
EXPERIMENT_LOG = ROOT / "experiments" / "log.csv"  # one row per run; in git


# ── External data locations ───────────────────────────────────────────────────


class SourceConfig(BaseSettings):
    """
    Where the raw research data lives (outside the repo).

    Override via BLINK_* environment variables:
      BLINK_VIDEO_DIR, BLINK_ANNOTATION_FILE, BLINK_BORIS_PROJECT
    """

    model_config = SettingsConfigDict(env_prefix="BLINK_", frozen=True)

    video_dir: Path | None = None
    annotation_file: Path | None = None   # BORIS Excel export
    boris_project: Path | None = None     # BORIS project (.boris, JSON)


# ── Label conventions ─────────────────────────────────────────────────────────


class LabelConfig(BaseSettings):
    """
    BORIS behaviour codes and frame-rate assumptions.

    The codes come from the researchers' ethogram, as defined in the .boris
    project (see docs/context/annotation-format.md). Codes are compared after
    normalisation ("0,1", 0.1 and "0.1" are equal).
    """

    model_config = SettingsConfigDict(env_prefix="BLINK_LABEL_", frozen=True)

    blink_code: str = "0.1"         # POINT: the target
    not_visible_code: str = "0.2"   # STATE: eyes not visible (head turned, occluded)
    eyes_closed_code: str = "0.3"   # STATE: eyes closed (defined, unused in the chimp sample)
    expected_fps: float = Field(default=25.0, gt=0)  # fallback if the export has no FPS column


# ── Train / validation / test split ───────────────────────────────────────────


class SplitConfig(BaseSettings):
    """
    Session-level split (see src/data/split.py).

    The salt is part of the hash: changing it reshuffles every session, so it
    is only changed deliberately (and the old test set is then burnt).
    """

    model_config = SettingsConfigDict(env_prefix="BLINK_SPLIT_", frozen=True)

    val_fraction: float = Field(default=0.15, ge=0, lt=1)
    test_fraction: float = Field(default=0.15, gt=0, lt=1)
    salt: str = "blink-split-v1"

    @model_validator(mode="after")
    def _fractions_leave_training_data(self) -> "SplitConfig":
        if self.val_fraction + self.test_fraction >= 1:
            raise ValueError("val_fraction + test_fraction must be < 1")
        return self


SPLITS_FILE = DATA_DIR / "splits.json"


# ── Frame selection and cropping ──────────────────────────────────────────────


class FrameConfig(BaseSettings):
    """
    Which frames become training images (see src/data/frames.py).

    Offsets are in frames relative to the annotated blink frame. One blink
    checked by eye (Obaye_MakalaH1-9, 9.28 s): open at −3, half at −2, closed
    from −1 to at least +3. So ±1 is safely closed; ±2/±3 are kept as
    "transition" for inspection only.
    """

    model_config = SettingsConfigDict(env_prefix="BLINK_FRAMES_", frozen=True)

    closed_offsets: list[int] = [-1, 0, 1]
    transition_offsets: list[int] = [-3, -2, 2, 3]
    open_min_distance_s: float = Field(default=0.5, gt=0)   # from any blink
    open_margin_s: float = Field(default=0.2, ge=0)         # from not-visible periods
    open_per_blink: float = Field(default=3.0, ge=0)        # ≈ balances closed (3 per blink)
    open_per_video: int = Field(default=1, ge=0)            # extra variety, also from blink-free clips
    open_min_spacing: int = Field(default=12, ge=1)         # frames between open samples
    not_visible_edge: int = Field(default=2, ge=0)          # frames skipped at period edges
    not_visible_per_period: int = Field(default=2, ge=0)
    not_visible_min_spacing: int = Field(default=12, ge=1)


class CropConfig(BaseSettings):
    """Geometry of the eye and face crops (see src/data/crops.py)."""

    model_config = SettingsConfigDict(env_prefix="BLINK_CROP_", frozen=True)

    eye_margin: float = Field(default=0.25, ge=0)   # extra width on each side, as fraction of eye span
    eye_aspect: float = Field(default=3.0, gt=0)    # width / height of the eye crop
    eye_size: tuple[int, int] = (384, 128)          # saved eye crop (w, h)
    face_margin: float = Field(default=0.1, ge=0)   # around the detector box
    face_size: int = Field(default=256, gt=0)       # saved face crop (square)
    det_threshold: float = Field(default=0.3, gt=0, lt=1)
    device: str = "mps"


class TrainConfig(BaseSettings):
    """
    One training run (src/model/train.py). Change one thing at a time.

    Override via BLINK_TRAIN_* environment variables or the CLI, e.g.
      BLINK_TRAIN_ARCH=resnet18 python -m src.model.train
    """

    model_config = SettingsConfigDict(env_prefix="BLINK_TRAIN_", frozen=True)

    arch: str = "mobilenetv3_small_100"   # any timm model name
    pretrained: bool = True
    freeze_backbone: bool = False         # train only the new classifier head
    crop_kind: Literal["eyes", "faces"] = "eyes"
    img_size: tuple[int, int] = (96, 288)  # (h, w); eye crops are 1:3, faces use (h, h)
    epochs: int = Field(default=15, ge=1)
    batch_size: int = Field(default=32, ge=1)
    lr: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    seed: int = 0
    device: str = "mps"
    min_eye_confidence: float = Field(default=0.0, ge=0, le=1)  # drop crops with unsure eye landmarks
    notes: str = ""


FRAMES_DIR = DATA_DIR / "frames"     # manifest.json
CROPS_DIR = DATA_DIR / "crops"       # eyes/, faces/, records/


# ── Event-level evaluation ────────────────────────────────────────────────────


class EvalConfig(BaseSettings):
    """
    Settings for comparing detected with annotated blinks.

    tolerance_s: a detection counts as correct if it lies within ± this many
    seconds of an annotated blink. 0.1 s (= 2.5 frames at 25 fps) is a
    placeholder until the researchers say what they need.
    """

    model_config = SettingsConfigDict(env_prefix="BLINK_EVAL_", frozen=True)

    tolerance_s: float = Field(default=0.1, gt=0)
