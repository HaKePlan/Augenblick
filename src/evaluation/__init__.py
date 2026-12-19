"""Frame-level metrics, frames -> blink events, event-level comparison with BORIS.
Depends on: shared, data, model."""

from src.evaluation.blinks import closed_runs, detect_all, detect_events, outside_not_visible, smoothed_closed, usable_frames, write_events_csv
from src.evaluation.frame_eval import (calibration, metrics_by_species, metrics_table,
                                        most_confident_errors, offset_profile, wilson_interval)
from src.evaluation.demo import (classify_events, demo_still, highlight_clips, render_demo,
                                 render_highlights)
from src.evaluation.events import evaluate_events, evaluation_summary, match_times, timing_stats
from src.evaluation.plots import (plot_calibration, plot_confusion, plot_error_gallery, plot_offset_profile,
                                  plot_pr_roc, plot_timeline)

__all__ = [
    "calibration",
    "classify_events",
    "closed_runs",
    "demo_still",
    "detect_all",
    "detect_events",
    "evaluate_events",
    "evaluation_summary",
    "highlight_clips",
    "match_times",
    "metrics_by_species",
    "metrics_table",
    "most_confident_errors",
    "offset_profile",
    "outside_not_visible",
    "plot_calibration",
    "plot_confusion",
    "plot_error_gallery",
    "plot_offset_profile",
    "plot_pr_roc",
    "plot_timeline",
    "render_demo",
    "render_highlights",
    "smoothed_closed",
    "timing_stats",
    "usable_frames",
    "wilson_interval",
    "write_events_csv",
]
