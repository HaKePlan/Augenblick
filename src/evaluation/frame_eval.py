"""
Pipeline step 5b: frame-level evaluation of crop predictions, for the report.

Built along the lecturer's evaluation notebook (giraffenpuzzle-evaluation):
per-class metrics, train vs. test, most-confused images, calibration with
Wilson intervals; plus two project-specific views: metrics per species and
p(closed) by frame offset from the annotated blink (half-closed frames).
"""

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from src.data import time_to_frame
from src.model import prediction_metrics
from src.shared import (CLASSES, BorisAnnotations, CalibrationBin, CropPrediction, FrameMetrics, LabelConfig,
                        OffsetRow)


def metrics_table(metrics: FrameMetrics) -> str:
    """Precision / recall / F1 / support per class, plus accuracy and macro-F1."""
    def fmt(v: float | None) -> str:
        return "    –" if v is None else f"{v:5.2f}"

    lines = [f"{'class':12s} {'prec':>5s} {'rec':>5s} {'F1':>5s} {'n':>6s}"]
    for name, m in metrics.per_class.items():
        lines.append(f"{name:12s} {fmt(m.precision)} {fmt(m.recall)} {fmt(m.f1)} {m.support:6d}")
    lines.append(f"accuracy {fmt(metrics.accuracy)}   macro-F1 {fmt(metrics.macro_f1)}")
    return "\n".join(lines)


def metrics_by_species(predictions: Sequence[CropPrediction]) -> dict[str, FrameMetrics]:
    """Frame metrics per species (predictions without species under "unknown")."""
    groups: dict[str, list[CropPrediction]] = defaultdict(list)
    for p in predictions:
        groups[p.species or "unknown"].append(p)
    return {name: prediction_metrics(group) for name, group in sorted(groups.items())}


def most_confident_errors(predictions: Sequence[CropPrediction], n: int = 16) -> list[CropPrediction]:
    """Wrong predictions (training classes only), most confident first."""
    wrong = [p for p in predictions if p.label in CLASSES and p.predicted != p.label]
    return sorted(wrong, key=lambda p: p.confidence, reverse=True)[:n]


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % confidence interval for a proportion k/n (robust for small n)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def calibration(predictions: Sequence[CropPrediction], n_bins: int = 10) -> list[CalibrationBin]:
    """Accuracy per confidence bin (training classes only).

    Confidence = the largest class probability, so it is ≥ 1/3; the bins
    still span [0, 1] to keep the plot comparable with the lecturer's.
    """
    scored = [p for p in predictions if p.label in CLASSES]
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == n_bins - 1
        inside = [p for p in scored if low <= p.confidence < high or (last and p.confidence == 1.0)]
        k = sum(p.predicted == p.label for p in inside)
        lo, hi = wilson_interval(k, len(inside)) if inside else (None, None)
        bins.append(CalibrationBin(
            low=float(low), high=float(high), n=len(inside),
            mean_confidence=float(np.mean([p.confidence for p in inside])) if inside else None,
            accuracy=k / len(inside) if inside else None, ci_low=lo, ci_high=hi,
        ))
    return bins


def offset_profile(
    predictions: Sequence[CropPrediction],
    annotations: BorisAnnotations,
    labels: LabelConfig | None = None,
    max_offset: int = 3,
) -> list[OffsetRow]:
    """Mean p(closed) of closed and transition crops by frame offset from the nearest blink.

    Shows how sharp the model's open/closed boundary is around a blink:
    offsets ±1 and 0 were trained as closed, ±2/±3 never seen in training.
    Blink times become frames as in frame selection: the video's FPS from the
    export, else labels.expected_fps.
    """
    fallback = (labels or LabelConfig()).expected_fps
    fps = {v.video_id: v.fps or fallback for v in annotations.videos}
    blinks: dict[str, list[int]] = defaultdict(list)
    for e in annotations.events:
        if e.event_type == "blink":
            blinks[e.video_id].append(time_to_frame(e.start_s, fps.get(e.video_id, fallback)))
    by_offset: dict[int, list[CropPrediction]] = defaultdict(list)
    closed = CLASSES.index("closed")
    for p in predictions:
        if p.label not in ("closed", "transition") or not blinks.get(p.video_id):
            continue
        offset = min((p.frame - b for b in blinks[p.video_id]), key=abs)
        if abs(offset) <= max_offset:
            by_offset[offset].append(p)
    return [
        OffsetRow(offset=o, n=len(group),
                  mean_p_closed=float(np.mean([p.probs[closed] for p in group])),
                  share_predicted_closed=float(np.mean([p.predicted == "closed" for p in group])))
        for o, group in sorted(by_offset.items())
    ]
