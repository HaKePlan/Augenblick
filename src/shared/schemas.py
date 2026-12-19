"""
Pydantic v2 data models: the single source of truth for structured data that
crosses a function boundary. Add new models here, not as ad-hoc dicts.

All models are frozen (immutable).
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from src.shared.config import CropConfig

NonNegativeSeconds = Annotated[float, Field(ge=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]

Species = Literal["orangutan", "chimpanzee"]
EyeState = Literal["open", "closed"]
EventType = Literal["blink", "eyes_closed", "not_visible"]
SplitName = Literal["train", "val", "test"]
# closed/open/not_visible are training classes; transition (half-closed frames
# around a blink) is only used for inspection and evaluation.
FrameLabel = Literal["open", "closed", "not_visible", "transition"]
CropStatus = Literal["ok", "no_face", "read_error"]
TrainClass = Literal["open", "closed", "not_visible"]
CLASSES: tuple[TrainClass, ...] = ("open", "closed", "not_visible")  # index = class id
CropKind = Literal["eyes", "faces"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


# ── Annotations ───────────────────────────────────────────────────────────────


class EyeEvent(_Frozen):
    """One annotated (or detected) eye event in one video, in seconds.

    A blink is a point in time (start_s == stop_s); eyes_closed and
    not_visible are intervals.
    """

    video_id: str = Field(min_length=1)  # = BORIS "Observation id"
    subject: str = Field(min_length=1)
    event_type: EventType
    start_s: NonNegativeSeconds
    stop_s: NonNegativeSeconds

    @model_validator(mode="after")
    def _stop_not_before_start(self) -> "EyeEvent":
        if self.stop_s < self.start_s:
            raise ValueError(f"stop_s ({self.stop_s}) < start_s ({self.start_s})")
        return self


class VideoInfo(_Frozen):
    """Per-video metadata found in the BORIS export."""

    video_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    sheet: str
    species: Species | None = None
    media_duration_s: NonNegativeSeconds | None = None
    fps: Annotated[float, Field(gt=0)] | None = None
    description: str = ""  # free-text note, e.g. "Camera bad positioned"


class LoadIssue(_Frozen):
    """A row that was skipped or looks suspicious, with its location in the file."""

    sheet: str
    row: int  # 1-based Excel row number (header = row 1)
    message: str


class BorisAnnotations(_Frozen):
    """Eye events loaded from a BORIS export, plus everything worth checking."""

    source: str
    events: tuple[EyeEvent, ...]
    videos: tuple[VideoInfo, ...]
    issues: tuple[LoadIssue, ...]


# ── Video files ↔ observations ────────────────────────────────────────────────


class VideoMatch(_Frozen):
    """A video file on disk linked to its BORIS observation."""

    video_id: str = Field(min_length=1)
    path: str


class VideoMatchReport(_Frozen):
    """Result of linking video files to observations via the .boris project.

    matched: files with an observation.
    unmatched_files: video files no observation refers to (no annotation).
    missing_files: observations whose video file is not in the folder.
    """

    matched: tuple[VideoMatch, ...]
    unmatched_files: tuple[str, ...]
    missing_files: tuple[str, ...]


# ── Train / validation / test split ───────────────────────────────────────────


class SplitAssignment(_Frozen):
    """Which split one observation (clip) belongs to, and via which session."""

    video_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    session: str = Field(min_length=1)  # "<subject>_<YYYY-MM-DD>", or the video id if no date
    split: SplitName


class SplitTable(_Frozen):
    """The complete split, as written to data/splits.json."""

    salt: str
    val_fraction: float
    test_fraction: float
    assignments: tuple[SplitAssignment, ...]
    undated: tuple[str, ...] = ()  # video ids whose session fell back to the video id


# ── Frame samples and crops ───────────────────────────────────────────────────


class FrameSample(_Frozen):
    """One video frame selected for the image dataset, with its label."""

    video_id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    split: SplitName
    frame: NonNegativeInt
    time_s: NonNegativeSeconds
    label: FrameLabel
    blink_offset: int | None = None  # frames relative to the annotated blink (closed/transition)


class FrameManifest(_Frozen):
    """All selected frames, plus the settings that produced them."""

    config: dict[str, float | int | str | list[int]]
    samples: tuple[FrameSample, ...]


class Detection(_Frozen):
    """One face found by the face analyzer (pixel coordinates in the frame)."""

    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    eye_points: tuple[tuple[float, float], ...] = Field(min_length=12, max_length=12)
    eye_confidence: float  # mean landmark score of the 12 eye points


class CropRecord(_Frozen):
    """Result of face detection and cropping for one FrameSample."""

    video_id: str
    frame: NonNegativeInt
    split: SplitName
    label: FrameLabel
    status: CropStatus
    face_score: float | None = None
    face_box: tuple[float, float, float, float] | None = None   # x1, y1, x2, y2 in the frame
    eye_box: tuple[float, float, float, float] | None = None
    eye_confidence: float | None = None  # mean landmark score of the 12 eye points
    eye_path: str | None = None   # relative to the crops directory
    face_path: str | None = None


# ── Frame-level metrics and training runs ─────────────────────────────────────


class ClassMetrics(_Frozen):
    precision: float | None
    recall: float | None
    f1: float | None
    support: NonNegativeInt


class FrameMetrics(_Frozen):
    """Frame-level classification metrics. Confusion rows = true, columns = predicted."""

    classes: tuple[str, ...]
    confusion: tuple[tuple[int, ...], ...]
    accuracy: float | None
    macro_f1: float | None
    per_class: dict[str, ClassMetrics]


class EpochResult(_Frozen):
    epoch: NonNegativeInt
    train_accuracy: float | None
    val_accuracy: float | None
    val_macro_f1: float | None
    val_recall_closed: float | None
    seconds: float


class RunSummary(_Frozen):
    """What a training run produced (written next to the checkpoint)."""

    run_id: str
    git_commit: str
    config: dict
    n_images: dict[str, dict[str, int]]   # split → class → count
    best_epoch: NonNegativeInt
    history: tuple[EpochResult, ...]
    train_metrics: FrameMetrics
    val_metrics: FrameMetrics


# ── Event-level evaluation ────────────────────────────────────────────────────


class MatchedPair(_Frozen):
    """An annotated event matched to a detected event within the tolerance."""

    annotated_s: NonNegativeSeconds
    detected_s: NonNegativeSeconds

    @computed_field
    @property
    def error_s(self) -> float:
        """Signed timing error: positive = detection later than the annotation."""
        return self.detected_s - self.annotated_s


class DetectionCounts(_Frozen):
    """True/false positives and false negatives, with derived rates.

    Rates are None when undefined (division by zero), never a fake 0 or 1.
    """

    tp: NonNegativeInt
    fp: NonNegativeInt
    fn: NonNegativeInt

    @computed_field
    @property
    def precision(self) -> float | None:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else None

    @computed_field
    @property
    def recall(self) -> float | None:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else None

    @computed_field
    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or p + r == 0:
            return None
        return 2 * p * r / (p + r)


class TimingStats(_Frozen):
    """Timing errors of matched events, in seconds (signed: detected − annotated)."""

    n: NonNegativeInt
    mean_s: float | None
    median_s: float | None
    mean_abs_s: float | None


class VideoEventResult(_Frozen):
    """Event-level comparison for one video."""

    video_id: str
    n_annotated: NonNegativeInt
    n_detected: NonNegativeInt
    counts: DetectionCounts
    matches: tuple[MatchedPair, ...]


class EventEvaluation(_Frozen):
    """Event-level comparison over several videos (counts summed over videos)."""

    event_type: EventType
    tolerance_s: Annotated[float, Field(gt=0)]
    per_video: tuple[VideoEventResult, ...]
    total: DetectionCounts
    timing: TimingStats


# ── Whole-video inference ─────────────────────────────────────────────────────


class VideoScores(_Frozen):
    """Per-frame class probabilities for one video, column-wise (one entry per frame).

    Frames without a usable face have None in every probability column.
    """

    video_id: str
    run_id: str                       # model that produced the scores
    fps: float = Field(gt=0)
    stride: int = Field(ge=1)
    min_eye_confidence: float
    crop_config: CropConfig           # crop geometry used; the cache is only reused if it matches
    expected_frames: int | None = None  # frame count the file reports (None if unknown)
    face_score: tuple[float | None, ...]
    p_open: tuple[float | None, ...]
    p_closed: tuple[float | None, ...]
    p_not_visible: tuple[float | None, ...]
    # Boxes used for each frame (x1, y1, x2, y2 in the full frame), for the demo
    # video; empty in score files written before they were added.
    face_box: tuple[tuple[float, float, float, float] | None, ...] = ()
    eye_box: tuple[tuple[float, float, float, float] | None, ...] = ()

    @model_validator(mode="after")
    def _same_length(self) -> "VideoScores":
        n = len(self.face_score)
        if any(len(c) != n for c in (self.p_open, self.p_closed, self.p_not_visible)):
            raise ValueError("all score columns must have one entry per frame")
        if any(len(c) not in (0, n) for c in (self.face_box, self.eye_box)):
            raise ValueError("box columns must be empty or have one entry per frame")
        return self

    @property
    def has_boxes(self) -> bool:
        return len(self.eye_box) == self.n_frames

    @property
    def n_frames(self) -> int:
        return len(self.face_score)


# ── Frame-level evaluation ────────────────────────────────────────────────────


class CropPrediction(_Frozen):
    """Model output for one crop (training class or transition frame)."""

    video_id: str
    frame: NonNegativeInt
    split: SplitName
    label: FrameLabel                 # true label; "transition" has no training class
    species: Species | None = None
    crop_path: str                    # relative to the crops directory
    probs: tuple[float, float, float]  # in CLASSES order

    @property
    def predicted(self) -> TrainClass:
        return CLASSES[max(range(len(CLASSES)), key=lambda i: self.probs[i])]

    @property
    def confidence(self) -> float:
        return max(self.probs)


class CalibrationBin(_Frozen):
    """Predictions with confidence in [low, high): how often were they right?"""

    low: float
    high: float
    n: NonNegativeInt
    mean_confidence: float | None
    accuracy: float | None
    ci_low: float | None   # 95 % Wilson interval of the accuracy
    ci_high: float | None


class OffsetRow(_Frozen):
    """Mean p(closed) of crops at a given frame offset from the annotated blink."""

    offset: int
    n: NonNegativeInt
    mean_p_closed: float
    share_predicted_closed: float


# ── HSV extraction (report figure) ────────────────────────────────────────────


class HsvRegion(_Frozen):
    """One connected foreground region (in the downscaled image)."""

    area: NonNegativeInt
    box: tuple[int, int, int, int]   # x1, y1, x2, y2


class HsvResult(BaseModel):
    """Intermediate images of the HSV extraction, for plotting (RGB / boolean masks)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    image: Any       # np.ndarray, downscaled RGB with blanked borders
    mask: Any        # np.ndarray bool, after thresholding
    morphed: Any     # np.ndarray bool, after erosion + dilation
    regions: tuple[HsvRegion, ...]   # kept regions (≥ min_pixels), largest first


# ── Demo video ────────────────────────────────────────────────────────────────


DemoStatus = Literal["found", "missed", "false_alarm", "not_scored"]


class DemoEvent(_Frozen):
    """One blink shown in the demo, classified like in the event evaluation.

    found: BORIS blink with a model blink within the tolerance (partner_s = model time);
    missed: BORIS blink without one; false_alarm: model blink without a BORIS blink;
    not_scored: inside an annotated "not visible" period (not evaluated).
    """

    time_s: float
    source: Literal["boris", "model"]
    status: DemoStatus
    partner_s: float | None = None
