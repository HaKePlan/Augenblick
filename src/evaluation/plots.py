"""Figures for the notebooks and the report."""

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.blinks import smoothed_closed, usable_frames
from src.shared import BlinkConfig, EyeEvent, FrameMetrics, VideoScores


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
