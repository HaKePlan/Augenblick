"""
Event-level evaluation: compare detected with annotated eye events.

A detected blink is a true positive if it lies within ± tolerance_s of an
annotated blink. Every annotated and every detected blink is used at most
once (one-to-one matching), so two detections of the same blink give one TP
and one FP, and one detection between two blinks only counts once.

Matching is done per video with a greedy sweep over time-sorted events: each
annotated blink takes the earliest still-unmatched detection inside its
window. With the same window width for every event, this finds the maximum
possible number of matches. It does not always pick the closest partner when
two blinks lie within one tolerance window of each other, which can slightly
inflate the reported timing error in such bursts.
"""

import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence

from src.shared import (
    DetectionCounts,
    EvalConfig,
    EventEvaluation,
    EventType,
    EyeEvent,
    MatchedPair,
    TimingStats,
    VideoEventResult,
)


def match_times(
    annotated: Sequence[float], detected: Sequence[float], tolerance_s: float
) -> list[MatchedPair]:
    """One-to-one matching of two lists of timestamps within ± tolerance_s."""
    if tolerance_s <= 0:
        raise ValueError("tolerance_s must be positive")
    annotated = sorted(annotated)
    detected = sorted(detected)

    matches: list[MatchedPair] = []
    j = 0
    for a in annotated:
        # Detections too early for this (and every later) annotation are FPs.
        while j < len(detected) and detected[j] < a - tolerance_s:
            j += 1
        if j < len(detected) and detected[j] <= a + tolerance_s:
            matches.append(MatchedPair(annotated_s=a, detected_s=detected[j]))
            j += 1
    return matches


def timing_stats(matches: Iterable[MatchedPair]) -> TimingStats:
    """Summary of signed timing errors (detected − annotated)."""
    errors = [m.error_s for m in matches]
    if not errors:
        return TimingStats(n=0, mean_s=None, median_s=None, mean_abs_s=None)
    return TimingStats(
        n=len(errors),
        mean_s=statistics.fmean(errors),
        median_s=statistics.median(errors),
        mean_abs_s=statistics.fmean(abs(e) for e in errors),
    )


def evaluate_events(
    annotated: Iterable[EyeEvent],
    detected: Iterable[EyeEvent],
    event_type: EventType = "blink",
    config: EvalConfig | None = None,
    video_ids: Iterable[str] | None = None,
) -> EventEvaluation:
    """Compare detected with annotated events of one type, per video.

    Events are compared by their start time.

    video_ids restricts the evaluation to these videos (e.g. the test split).
    Without it, every video that appears in either list is evaluated, so a
    video the detector never ran on counts as all misses: pass video_ids
    explicitly whenever that could happen.
    """
    config = config or EvalConfig()
    tolerance = config.tolerance_s

    annotated_by_video: dict[str, list[float]] = defaultdict(list)
    detected_by_video: dict[str, list[float]] = defaultdict(list)
    for event in annotated:
        if event.event_type == event_type:
            annotated_by_video[event.video_id].append(event.start_s)
    for event in detected:
        if event.event_type == event_type:
            detected_by_video[event.video_id].append(event.start_s)

    if video_ids is None:
        videos = sorted(set(annotated_by_video) | set(detected_by_video))
    else:
        videos = sorted(set(video_ids))

    per_video: list[VideoEventResult] = []
    all_matches: list[MatchedPair] = []
    tp = fp = fn = 0
    for video_id in videos:
        ann = annotated_by_video.get(video_id, [])
        det = detected_by_video.get(video_id, [])
        matches = match_times(ann, det, tolerance)
        counts = DetectionCounts(
            tp=len(matches), fp=len(det) - len(matches), fn=len(ann) - len(matches)
        )
        per_video.append(
            VideoEventResult(
                video_id=video_id,
                n_annotated=len(ann),
                n_detected=len(det),
                counts=counts,
                matches=tuple(matches),
            )
        )
        all_matches += matches
        tp, fp, fn = tp + counts.tp, fp + counts.fp, fn + counts.fn

    return EventEvaluation(
        event_type=event_type,
        tolerance_s=tolerance,
        per_video=tuple(per_video),
        total=DetectionCounts(tp=tp, fp=fp, fn=fn),
        timing=timing_stats(all_matches),
    )


def evaluation_summary(evaluation: EventEvaluation) -> str:
    """Per-video and total counts, precision/recall/F1 and timing error as text."""
    def rate(v: float | None) -> str:
        return "   –" if v is None else f"{v:4.2f}"

    lines = [f"{evaluation.event_type} events, tolerance ±{evaluation.tolerance_s:.3f} s",
             f"{'video':32s} {'ann':>4s} {'det':>4s} {'tp':>4s} {'fp':>4s} {'fn':>4s}  prec  rec    F1"]
    for r in evaluation.per_video:
        c = r.counts
        lines.append(f"{r.video_id:32s} {r.n_annotated:4d} {r.n_detected:4d} {c.tp:4d} {c.fp:4d} {c.fn:4d}"
                     f"  {rate(c.precision)}  {rate(c.recall)}  {rate(c.f1)}")
    c = evaluation.total
    lines.append(f"{'TOTAL':32s} {c.tp + c.fn:4d} {c.tp + c.fp:4d} {c.tp:4d} {c.fp:4d} {c.fn:4d}"
                 f"  {rate(c.precision)}  {rate(c.recall)}  {rate(c.f1)}")
    t = evaluation.timing
    if t.n:
        lines.append(f"timing (detected − annotated, {t.n} matches): mean {t.mean_s * 1000:+.0f} ms, "
                     f"median {t.median_s * 1000:+.0f} ms, mean |error| {t.mean_abs_s * 1000:.0f} ms")
    return "\n".join(lines)
