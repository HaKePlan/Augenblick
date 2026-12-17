"""Figures for the notebooks and the report."""

import matplotlib.pyplot as plt
import numpy as np

from src.shared import FrameMetrics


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
