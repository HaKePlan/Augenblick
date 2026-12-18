"""Figures for the notebooks and the report."""

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.evaluation.blinks import smoothed_closed, usable_frames
from src.shared import (CLASSES, CROPS_DIR, BlinkConfig, CalibrationBin, CropPrediction, EyeEvent, FrameMetrics,
                        OffsetRow, VideoScores)


def plot_confusion(metrics: FrameMetrics, title: str = "", ax: plt.Axes | None = None) -> plt.Axes:
    """Confusion matrix with counts and row-normalised share (= recall per true class)."""
    ax = ax or plt.subplots(figsize=(4, 3.5))[1]
    counts = np.array(metrics.confusion)
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            ax.text(j, i, f"{counts[i, j]}\n{shares[i, j]:.0%}", ha="center", va="center",
                    color="white" if shares[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(metrics.classes)), metrics.classes)
    ax.set_yticks(range(len(metrics.classes)), metrics.classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    return ax


def plot_timeline(
    scores: VideoScores,
    config: BlinkConfig,
    annotated: Iterable[EyeEvent] = (),
    detected: Iterable[EyeEvent] = (),
    window_s: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Smoothed p(closed) over time with threshold, annotated and detected events.

    Grey background: frames without a usable face. Orange spans: annotated
    "not visible" periods. Black ticks at the top: annotated blinks; red
    ticks below them: detected blinks.
    """
    ax = ax or plt.subplots(figsize=(14, 3))[1]
    t = np.arange(scores.n_frames) / scores.fps
    unusable = ~usable_frames(scores)
    ax.fill_between(t, 0, 1, where=unusable, color="0.85", step="mid", linewidth=0, label="no usable face")
    ax.plot(t, smoothed_closed(scores, config), lw=1, label="p(closed), smoothed")
    ax.axhline(config.closed_threshold, color="0.4", ls="--", lw=0.8)
    first_nv = True
    for e in annotated:
        if e.video_id != scores.video_id:
            continue
        if e.event_type == "not_visible":
            ax.axvspan(e.start_s, e.stop_s, color="tab:orange", alpha=0.2, lw=0,
                       label="annotated not visible" if first_nv else None)
            first_nv = False
        elif e.event_type == "blink":
            ax.plot([e.start_s] * 2, [1.02, 1.12], color="black", lw=1.5, clip_on=False)
    for e in detected:
        if e.video_id == scores.video_id and e.event_type == "blink":
            ax.plot([e.start_s] * 2, [0.9, 1.0], color="tab:red", lw=1.5)
    ax.set_ylim(0, 1.15)
    ax.set_xlim(*(window_s or (0, t[-1] if len(t) else 1)))
    ax.set_xlabel("time (s)")
    ax.set_title(f"{scores.video_id}   (black = annotated blink, red = detected blink)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    return ax


def plot_error_gallery(errors: Sequence[CropPrediction], crops_dir: Path = CROPS_DIR, cols: int = 4) -> plt.Figure:
    """Crops of wrong predictions with true label, prediction and confidence."""
    rows = max(1, math.ceil(len(errors) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 1.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, p in zip(axes.flat, errors):
        image = cv2.imread(str(crops_dir / p.crop_path))
        if image is not None:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(f"true {p.label} → {p.predicted} ({p.confidence:.0%})\n{p.video_id} f{p.frame}", fontsize=7)
    fig.tight_layout()
    return fig


def plot_pr_roc(predictions: Sequence[CropPrediction], title: str = "") -> plt.Figure:
    """One-vs-rest precision-recall and ROC curves per class (training classes only)."""
    scored = [p for p in predictions if p.label in CLASSES]
    probs = np.array([p.probs for p in scored])
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(10, 4))
    for i, name in enumerate(CLASSES):
        truth = np.array([p.label == name for p in scored])
        if truth.all() or not truth.any():
            continue
        precision, recall, _ = precision_recall_curve(truth, probs[:, i])
        ax_pr.plot(recall, precision, label=f"{name} (AP {average_precision_score(truth, probs[:, i]):.2f})")
        fpr, tpr, _ = roc_curve(truth, probs[:, i])
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(truth, probs[:, i]):.2f})")
    ax_pr.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02), title=f"precision-recall {title}")
    ax_roc.plot([0, 1], [0, 1], color="0.6", ls="--", lw=0.8)
    ax_roc.set(xlabel="false positive rate", ylabel="true positive rate", title=f"ROC {title}")
    for ax in (ax_pr, ax_roc):
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_calibration(bins: Sequence[CalibrationBin], title: str = "", ax: plt.Axes | None = None) -> plt.Axes:
    """Accuracy per confidence bin with 95 % Wilson intervals; diagonal = perfectly calibrated."""
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    used = [b for b in bins if b.n]
    x = [b.mean_confidence for b in used]
    y = [b.accuracy for b in used]
    err = [[a - b.ci_low for a, b in zip(y, used)], [b.ci_high - a for a, b in zip(y, used)]]
    ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=0.8)
    ax.errorbar(x, y, yerr=err, fmt="o", capsize=3)
    for xi, yi, b in zip(x, y, used):
        ax.annotate(f"n={b.n}", (xi, yi), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="confidence (largest class probability)",
           ylabel="accuracy", title=f"calibration {title}")
    return ax


def plot_offset_profile(rows: Sequence[OffsetRow], ax: plt.Axes | None = None) -> plt.Axes:
    """Mean p(closed) by frame offset from the annotated blink (0 = marked frame)."""
    ax = ax or plt.subplots(figsize=(5, 3.5))[1]
    offsets = [r.offset for r in rows]
    ax.bar(offsets, [r.mean_p_closed for r in rows], color=["tab:blue" if abs(o) <= 1 else "tab:gray" for o in offsets])
    for r in rows:
        ax.text(r.offset, r.mean_p_closed + 0.02, f"n={r.n}", ha="center", fontsize=7)
    ax.set(ylim=(0, 1.1), xlabel="frame offset from annotated blink", ylabel="mean p(closed)",
           title="blue: trained as closed, grey: half-closed (never trained)")
    ax.title.set_fontsize(9)
    return ax
