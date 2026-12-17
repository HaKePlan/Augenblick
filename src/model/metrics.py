"""
Frame-level classification metrics (confusion matrix, per-class precision /
recall / F1, accuracy, macro-F1).

Lives in the model layer because training needs it to pick the best epoch;
the evaluation layer reuses it. Never report the loss as a metric.
"""

from collections.abc import Sequence

import numpy as np

from src.shared import CLASSES, ClassMetrics, FrameMetrics


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def frame_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], classes: Sequence[str] = CLASSES
) -> FrameMetrics:
    """Metrics for integer class ids (index into `classes`)."""
    k = len(classes)
    confusion = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        confusion[t, p] += 1

    per_class = {}
    f1s = []
    for i, name in enumerate(classes):
        tp = int(confusion[i, i])
        precision = _ratio(tp, int(confusion[:, i].sum()))
        recall = _ratio(tp, int(confusion[i, :].sum()))
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall > 0
            else (0.0 if precision is not None or recall is not None else None)
        )
        support = int(confusion[i, :].sum())
        if support:
            f1s.append(f1 or 0.0)
        per_class[name] = ClassMetrics(precision=precision, recall=recall, f1=f1, support=support)

    total = int(confusion.sum())
    return FrameMetrics(
        classes=tuple(classes),
        confusion=tuple(tuple(int(v) for v in row) for row in confusion),
        accuracy=_ratio(int(np.trace(confusion)), total),
        macro_f1=float(np.mean(f1s)) if f1s else None,  # over classes present in y_true
        per_class=per_class,
    )
