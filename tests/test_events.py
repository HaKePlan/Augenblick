"""Tests for event-level evaluation with hand-made blink lists."""

import pytest

from src.evaluation import evaluate_events, match_times
from src.shared import DetectionCounts, EvalConfig, EyeEvent

TOL = 0.1


def blink(video, t):
    return EyeEvent(video_id=video, subject="x", event_type="blink", start_s=t, stop_s=t)


# ── match_times ───────────────────────────────────────────────────────────────


def test_perfect_match():
    matches = match_times([1.0, 2.0], [1.0, 2.0], TOL)
    assert [(m.annotated_s, m.detected_s) for m in matches] == [(1.0, 1.0), (2.0, 2.0)]


def test_outside_tolerance_is_no_match():
    assert match_times([1.0], [1.2], TOL) == []


def test_tolerance_boundary_is_inclusive():
    assert len(match_times([1.0], [1.1], 0.1 + 1e-9)) == 1


def test_double_detection_counts_once():
    assert len(match_times([1.0], [0.98, 1.02], TOL)) == 1


def test_one_detection_cannot_serve_two_blinks():
    assert len(match_times([1.0, 1.05], [1.03], TOL)) == 1


def test_greedy_finds_maximum_matching():
    # A naive "closest partner" rule would give 1.05 to 1.0 and leave 1.12 alone.
    matches = match_times([1.0, 1.12], [0.95, 1.05], TOL)
    assert len(matches) == 2


def test_unsorted_input():
    assert len(match_times([2.0, 1.0], [1.01, 2.01], TOL)) == 2


def test_signed_error():
    (m,) = match_times([1.0], [1.05], TOL)
    assert m.error_s == pytest.approx(0.05)


def test_rejects_non_positive_tolerance():
    with pytest.raises(ValueError):
        match_times([1.0], [1.0], 0)


# ── evaluate_events ───────────────────────────────────────────────────────────


def test_counts_and_rates():
    annotated = [blink("v1", 1.0), blink("v1", 2.0), blink("v1", 3.0), blink("v2", 5.0)]
    detected = [blink("v1", 1.03), blink("v1", 2.5), blink("v2", 5.0)]
    result = evaluate_events(annotated, detected, config=EvalConfig(tolerance_s=TOL))
    assert result.total == DetectionCounts(tp=2, fp=1, fn=2)
    assert result.total.precision == pytest.approx(2 / 3)
    assert result.total.recall == pytest.approx(2 / 4)
    assert [v.video_id for v in result.per_video] == ["v1", "v2"]
    assert result.timing.n == 2
    assert result.timing.mean_s == pytest.approx(0.015)


def test_videos_are_never_mixed():
    # Same time, different video: must not match.
    result = evaluate_events([blink("v1", 1.0)], [blink("v2", 1.0)], config=EvalConfig(tolerance_s=TOL))
    assert result.total == DetectionCounts(tp=0, fp=1, fn=1)


def test_other_event_types_are_ignored():
    closed = EyeEvent(video_id="v1", subject="x", event_type="eyes_closed", start_s=1.0, stop_s=3.0)
    result = evaluate_events([blink("v1", 1.0), closed], [blink("v1", 1.0)])
    assert result.total == DetectionCounts(tp=1, fp=0, fn=0)


def test_video_ids_restricts_evaluation():
    annotated = [blink("train", 1.0), blink("test", 1.0)]
    result = evaluate_events(annotated, [blink("test", 1.0)], video_ids=["test"])
    assert result.total == DetectionCounts(tp=1, fp=0, fn=0)


def test_undefined_rates_are_none():
    result = evaluate_events([], [], video_ids=["v1"])
    assert result.total.precision is None
    assert result.total.recall is None
    assert result.total.f1 is None
    assert result.timing.mean_s is None


def test_result_serialises_with_derived_metrics():
    result = evaluate_events([blink("v1", 1.0)], [blink("v1", 1.0)])
    dumped = result.model_dump_json()
    assert '"precision":1.0' in dumped and '"error_s":0.0' in dumped
