"""Frame-level metrics, frames -> blink events, event-level comparison with BORIS.
Depends on: shared, data, model."""

from src.evaluation.blinks import closed_runs, detect_all, detect_events, outside_not_visible, smoothed_closed, usable_frames, write_events_csv
from src.evaluation.events import evaluate_events, evaluation_summary, match_times, timing_stats
from src.evaluation.plots import plot_confusion, plot_timeline

__all__ = [
    "closed_runs",
    "detect_all",
    "detect_events",
    "evaluate_events",
    "evaluation_summary",
    "match_times",
    "outside_not_visible",
    "plot_confusion",
    "plot_timeline",
    "smoothed_closed",
    "timing_stats",
    "usable_frames",
    "write_events_csv",
]
