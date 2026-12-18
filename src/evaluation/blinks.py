"""
Pipeline step 6b: per-frame probabilities → blink events.

Notebook usage:
    events = detect_events(scores, BLINKS, subject="Bagus")
    write_events_csv(events, BLINKS_DIR / run_id / "Bagus_MobaliH1-7.csv")

Steps (all settings in BlinkConfig, tuned on validation videos only):
1. Usable frames: a face was found and the classifier doesn't say not_visible.
2. p(closed) is smoothed with a centred moving average over usable frames.
3. Closed frames: usable and smoothed p(closed) ≥ threshold.
4. Runs of closed frames; runs separated by ≤ merge_gap_frames are merged.
5. A run of min..max_closed_frames is a blink, a longer one is "eyes
   closed". Too-short runs are dropped, and so are blink-length runs without
   a usable open frame on both sides (they may be a cut-off longer closure).
Frame f is at time f / fps, the same convention as the BORIS loader.
"""

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from src.shared import BlinkConfig, BorisAnnotations, EyeEvent, VideoScores


def _column(values: tuple[float | None, ...]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def usable_frames(scores: VideoScores) -> np.ndarray:
    """Frames with a face that the classifier doesn't call not_visible."""
    p_open, p_closed, p_nv = (_column(c) for c in (scores.p_open, scores.p_closed, scores.p_not_visible))
    with np.errstate(invalid="ignore"):
        return ~np.isnan(p_closed) & (p_nv < np.maximum(p_open, p_closed))


def smoothed_closed(scores: VideoScores, config: BlinkConfig) -> np.ndarray:
    """Centred moving average of p(closed) over usable frames (NaN elsewhere)."""
    p = _column(scores.p_closed)
    usable = usable_frames(scores)
    if config.smooth_frames == 1:
        return np.where(usable, p, np.nan)
    kernel = np.ones(config.smooth_frames)
    values = np.convolve(np.where(usable, p, 0.0), kernel, mode="same")
    counts = np.convolve(usable.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(usable, values / counts, np.nan)


def closed_runs(closed: np.ndarray, merge_gap_frames: int) -> list[tuple[int, int]]:
    """(first, last) frame of each run of True, merging runs with small gaps."""
    runs: list[tuple[int, int]] = []
    padded = np.concatenate([[False], closed.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    for first, end in zip(edges[::2], edges[1::2]):
        if runs and first - runs[-1][1] - 1 <= merge_gap_frames:
            runs[-1] = (runs[-1][0], int(end) - 1)
        else:
            runs.append((int(first), int(end) - 1))
    return runs


def detect_events(scores: VideoScores, config: BlinkConfig, subject: str = "unknown") -> list[EyeEvent]:
    """Blink (and eyes_closed) events for one video."""
    with np.errstate(invalid="ignore"):
        closed = smoothed_closed(scores, config) >= config.closed_threshold
    usable = usable_frames(scores)

    def open_at(frame: int) -> bool:   # usable and not closed; outside the video = unknown
        return 0 <= frame < len(closed) and bool(usable[frame]) and not closed[frame]

    events = []
    for first, last in closed_runs(closed, config.merge_gap_frames):
        length = last - first + 1
        if length < config.min_closed_frames:
            continue
        if length <= config.max_closed_frames:
            if not (open_at(first - 1) and open_at(last + 1)):
                continue   # may be the cut-off end of a longer closure
            frame = first if config.timestamp == "start" else (first + last) // 2
            t = frame / scores.fps
            events.append(EyeEvent(video_id=scores.video_id, subject=subject, event_type="blink",
                                   start_s=t, stop_s=t))
        else:
            events.append(EyeEvent(video_id=scores.video_id, subject=subject, event_type="eyes_closed",
                                   start_s=first / scores.fps, stop_s=(last + 1) / scores.fps))
    return events


def detect_all(
    scores: Mapping[str, VideoScores], config: BlinkConfig, annotations: BorisAnnotations | None = None
) -> list[EyeEvent]:
    """detect_events for many videos; subjects taken from the annotations if given."""
    subjects = {v.video_id: v.subject for v in annotations.videos} if annotations else {}
    return [e for video_id in sorted(scores)
            for e in detect_events(scores[video_id], config, subjects.get(video_id, "unknown"))]


def outside_not_visible(events: Iterable[EyeEvent], annotations: BorisAnnotations) -> list[EyeEvent]:
    """Blinks that don't lie inside an annotated "not visible" period of their video.

    For the evaluation only: the researchers marked those stretches as not
    scoreable, so neither a detection nor an annotation there should count.
    Non-blink events are kept unchanged.
    """
    periods: dict[str, list[tuple[float, float]]] = {}
    for e in annotations.events:
        if e.event_type == "not_visible":
            periods.setdefault(e.video_id, []).append((e.start_s, e.stop_s))
    return [e for e in events
            if e.event_type != "blink"
            or not any(a <= e.start_s <= b for a, b in periods.get(e.video_id, ()))]


def write_events_csv(events: Iterable[EyeEvent], path: Path) -> None:
    """Detected events as CSV (one row per event), for the researchers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["video_id", "subject", "event_type", "start_s", "stop_s"]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fields, lineterminator="\n")
        writer.writeheader()
        for e in events:
            row = e.model_dump(include=set(fields))
            row["start_s"], row["stop_s"] = round(e.start_s, 3), round(e.stop_s, 3)
            writer.writerow(row)
