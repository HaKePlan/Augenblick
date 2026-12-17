"""Frame-level metrics, frames -> blink events, event-level comparison with BORIS.
Depends on: shared, data, model."""

from src.evaluation.events import evaluate_events, match_times, timing_stats

__all__ = ["evaluate_events", "match_times", "timing_stats"]
