"""
Central configuration for the blink-detection pipeline: paths and settings.

Settings are frozen Pydantic models. They are created **explicitly in the
notebooks** (e.g. ``TrainConfig(arch="resnet18", lr=3e-4, ...)``) so every
value a result depends on is visible there; nothing is read from environment
variables. The defaults below are documented starting points, not tuned
values. Instances are immutable; use ``model_copy(update={...})`` for variants.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ── Paths inside the repository ───────────────────────────────────────────────


def _find_repo_root() -> Path:
    """
    Resolve the repository root explicitly.

    This module lives at <root>/src/shared/config.py, so the root is two
    parents up. It is anchored on a marker file (pytest.ini) rather than
    assumed, because every data and output path hangs off it: a silently
    wrong root would write datasets and checkpoints into the wrong tree.
    """
    root = Path(__file__).resolve().parents[2]
    if not (root / "pytest.ini").exists():
        raise RuntimeError(f"Could not locate the repo root (looked at {root}, which has no pytest.ini).")
    return root


ROOT = _find_repo_root()
DATA_DIR = ROOT / "data"                       # everything below is gitignored
RAW_DIR = DATA_DIR / "raw"
VIDEO_DIR = RAW_DIR / "videos"                 # research videos (*.mp4)
ANNOTATION_DIR = RAW_DIR / "annotations"       # BORIS Excel exports + .boris projects
SPLITS_FILE = DATA_DIR / "splits.json"
FRAMES_DIR = DATA_DIR / "frames"               # manifest.json
CROPS_DIR = DATA_DIR / "crops"                 # eyes/, faces/, records/
MODEL_DIR = ROOT / "outputs" / "models"        # checkpoints; gitignored
RUN_DIR = ROOT / "outputs" / "runs"            # per-run metrics and plots; gitignored
EXPERIMENT_LOG = ROOT / "experiments" / "log.csv"  # one row per run; in git
SCORES_DIR = ROOT / "outputs" / "scores"       # per-frame class probabilities per model + video
BLINKS_DIR = ROOT / "outputs" / "blinks"       # detected blink timestamps (CSV) per model + video


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ── Annotation sources ────────────────────────────────────────────────────────


class AnnotationSource(_Settings):
    """One BORIS export with its project file, for one species."""

    export: Path    # BORIS Excel export (*_DataExport.xlsx)
    project: Path   # BORIS project (*.boris): video file names and recording dates
    species: Literal["orangutan", "chimpanzee"]


# ── Label conventions ─────────────────────────────────────────────────────────


class LabelConfig(_Settings):
    """
    BORIS behaviour codes and frame-rate assumptions.

    The codes come from the researchers' ethogram, as defined in the .boris
    project (see docs/context/annotation-format.md). Codes are compared after
    normalisation ("0,1", 0.1 and "0.1" are equal).
    """

    blink_code: str = "0.1"         # POINT: the target
    not_visible_code: str = "0.2"   # STATE: eyes not visible (head turned, occluded)
    eyes_closed_code: str = "0.3"   # STATE: eyes closed (almost never used)
    expected_fps: float = Field(default=25.0, gt=0)  # fallback if the export has no FPS column


# ── Train / validation / test split ───────────────────────────────────────────


class SplitConfig(_Settings):
    """
    Session-level split (see src/data/split.py).

    The salt is part of the hash: changing it reshuffles every session, so it
    is only changed deliberately (and the old test set is then burnt).
    """

    val_fraction: float = Field(default=0.15, ge=0, lt=1)
    test_fraction: float = Field(default=0.15, gt=0, lt=1)
    salt: str = "blink-split-v1"

    @model_validator(mode="after")
    def _fractions_leave_training_data(self) -> "SplitConfig":
        if self.val_fraction + self.test_fraction >= 1:
            raise ValueError("val_fraction + test_fraction must be < 1")
        return self


# ── Frame selection and cropping ──────────────────────────────────────────────


class FrameConfig(_Settings):
    """
    Which frames become training images (see src/data/frames.py).

    Offsets are in frames relative to the annotated blink frame. One blink
    checked by eye (Obaye_MakalaH1-9, 9.28 s): open at −3, half at −2, closed
    from −1 to at least +3. So ±1 is safely closed; ±2/±3 are kept as
    "transition" for inspection only.
    """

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


class CropConfig(_Settings):
    """Geometry of the eye and face crops (see src/data/crops.py)."""

    eye_margin: float = Field(default=0.25, ge=0)   # extra width on each side, as fraction of eye span
    eye_aspect: float = Field(default=3.0, gt=0)    # width / height of the eye crop
    eye_size: tuple[int, int] = (384, 128)          # saved eye crop (w, h)
    face_margin: float = Field(default=0.1, ge=0)   # around the detector box
    face_size: int = Field(default=256, gt=0)       # saved face crop (square)
    det_threshold: float = Field(default=0.3, gt=0, lt=1)
    device: str = "mps"


# ── Training ──────────────────────────────────────────────────────────────────


class TrainConfig(_Settings):
    """One training run (src/model/train.py). Change one thing at a time."""

    arch: str = "mobilenetv3_small_100"   # any timm model name
    pretrained: bool = True
    freeze_backbone: bool = False         # train only the new classifier head
    crop_kind: Literal["eyes", "faces"] = "eyes"
    img_size: tuple[int, int] = (96, 288)  # (h, w); eye crops are 1:3, faces use (h, h); ViTs: multiple of the patch size (DINOv2: 126 × 378)
    epochs: int = Field(default=15, ge=1)
    batch_size: int = Field(default=32, ge=1)
    lr: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    seed: int = 0
    device: str = "mps"
    min_eye_confidence: float = Field(default=0.0, ge=0, le=1)  # drop crops with unsure eye landmarks
    notes: str = ""


# ── Whole videos → blinks ─────────────────────────────────────────────────────


class InferConfig(_Settings):
    """
    Running a trained classifier over every frame of a video (src/model/infer.py).

    stride: PrimateFace (≈ 5 frames/s on the Mac) runs only on every n-th
    frame; the frames in between reuse that detection's eye/face box. The
    classifier itself runs on every frame. stride=1 = detect on every frame.
    min_eye_confidence: detections with less sure eye landmarks count as "no
    face" (those frames get no scores and can't produce blinks). Use the same
    value as in training.
    """

    stride: int = Field(default=5, ge=1)
    min_eye_confidence: float = Field(default=0.0, ge=0, le=1)
    batch_size: int = Field(default=64, ge=1)
    device: str = "mps"


class BlinkConfig(_Settings):
    """
    Per-frame probabilities → blink events (src/evaluation/blinks.py).

    Cheap to change: tune these on the validation videos, not on test.

    smooth_frames: centred moving average over p(closed); odd, 1 = no smoothing.
    closed_threshold: a frame is closed if smoothed p(closed) ≥ this and it
    has a face and isn't classified not_visible.
    merge_gap_frames: closed runs separated by at most this many frames are merged.
    min/max_closed_frames: a closed run of this length is a blink (at 25 fps,
    1–8 frames = 40–320 ms); longer runs are "eyes closed", not blinks. A
    blink needs a usable open frame on both sides: a run that touches a face
    gap, a not_visible frame or the video edge may be the cut-off end of a
    longer closure and is dropped.
    timestamp: which frame of a run gives the blink time. BORIS marks were
    seen to sit about one frame after the lid starts closing.
    """

    smooth_frames: int = Field(default=1, ge=1)
    closed_threshold: float = Field(default=0.5, gt=0, lt=1)
    merge_gap_frames: int = Field(default=1, ge=0)
    min_closed_frames: int = Field(default=1, ge=1)
    max_closed_frames: int = Field(default=8, ge=1)
    timestamp: Literal["start", "middle"] = "start"

    @model_validator(mode="after")
    def _odd_window(self) -> "BlinkConfig":
        if self.smooth_frames % 2 == 0:
            raise ValueError("smooth_frames must be odd (an even window shifts blink times by half a frame)")
        return self


# ── Event-level evaluation ────────────────────────────────────────────────────


class EvalConfig(_Settings):
    """
    Settings for comparing detected with annotated blinks.

    tolerance_s: a detection counts as correct if it lies within ± this many
    seconds of an annotated blink. 0.1 s (= 2.5 frames at 25 fps) is a
    placeholder until the researchers say what they need.
    """

    tolerance_s: float = Field(default=0.1, gt=0)
