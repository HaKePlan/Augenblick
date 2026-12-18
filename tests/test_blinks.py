"""Tests for per-frame probabilities → blink events."""

import pytest

import numpy as np
from pydantic import ValidationError

from src.evaluation import (closed_runs, detect_events, evaluate_events, evaluation_summary,
                            outside_not_visible, write_events_csv)
from src.shared import BlinkConfig, BorisAnnotations, CropConfig, EyeEvent, VideoScores


def scores(p_closed, p_not_visible=None, fps=25.0):
    n = len(p_closed)
    p_nv = p_not_visible or [0.0] * n
    p_open = [None if c is None else round(1 - c - v, 4) for c, v in zip(p_closed, p_nv)]
    p_nv = [None if c is None else v for c, v in zip(p_closed, p_nv)]
    return VideoScores(video_id="V", run_id="r", fps=fps, stride=1, min_eye_confidence=0.0,
                       crop_config=CropConfig(),
                       face_score=tuple(None if c is None else 0.9 for c in p_closed),
                       p_open=tuple(p_open), p_closed=tuple(p_closed), p_not_visible=tuple(p_nv))


CFG = BlinkConfig()


def test_closed_runs_and_merging():
    closed = np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)
    assert closed_runs(closed, 0) == [(1, 2), (4, 4), (7, 7)]
    assert closed_runs(closed, 1) == [(1, 4), (7, 7)]
    assert closed_runs(np.zeros(3, bool), 1) == []


def test_short_run_is_blink_long_run_is_eyes_closed():
    p = [0.1] * 10 + [0.9] * 3 + [0.1] * 10 + [0.9] * 12 + [0.1] * 5
    events = detect_events(scores(p), CFG, subject="Ana")
    assert [e.event_type for e in events] == ["blink", "eyes_closed"]
    assert events[0].start_s == pytest.approx(10 / 25) and events[0].subject == "Ana"
    assert (events[1].start_s, events[1].stop_s) == pytest.approx((23 / 25, 35 / 25))


def test_middle_timestamp():
    p = [0.1] * 10 + [0.9] * 3 + [0.1] * 10
    events = detect_events(scores(p), CFG.model_copy(update={"timestamp": "middle"}))
    assert events[0].start_s == pytest.approx(11 / 25)


def test_run_touching_a_face_gap_is_not_a_blink():
    # cut-off end of a long closure: 6 closed frames, then the face is lost (stride gap)
    p = [0.1] * 5 + [0.9] * 6 + [None] * 5 + [0.1] * 5
    assert detect_events(scores(p), CFG) == []
    # same with a frame the classifier calls not_visible
    nv = [0.0] * 11 + [0.9] + [0.0] * 5
    p = [0.1] * 5 + [0.9] * 6 + [0.05] + [0.1] * 5
    assert detect_events(scores(p, nv), CFG) == []


def test_run_at_the_video_edge_is_not_a_blink():
    assert detect_events(scores([0.9] * 3 + [0.1] * 10), CFG) == []
    assert detect_events(scores([0.1] * 10 + [0.9] * 3), CFG) == []


def test_long_closure_next_to_a_gap_is_still_eyes_closed():
    p = [0.1] * 5 + [0.9] * 12 + [None] * 5
    assert [e.event_type for e in detect_events(scores(p), CFG)] == ["eyes_closed"]


def test_smoothing_window_must_be_odd():
    with pytest.raises(ValidationError):
        BlinkConfig(smooth_frames=4)


def test_outside_not_visible_drops_blinks_in_annotated_periods():
    def ev(kind, start, stop=None, video="V"):
        return EyeEvent(video_id=video, subject="A", event_type=kind, start_s=start,
                        stop_s=start if stop is None else stop)
    ann = BorisAnnotations(source="x", events=(ev("not_visible", 2.0, 4.0),), videos=(), issues=())
    events = [ev("blink", 1.0), ev("blink", 3.0), ev("blink", 3.0, video="W"), ev("eyes_closed", 2.5, 3.5)]
    assert outside_not_visible(events, ann) == [events[0], events[2], events[3]]


def test_smoothing_removes_a_single_noisy_frame():
    p = [0.1] * 10 + [0.6] + [0.1] * 10
    assert len(detect_events(scores(p), CFG)) == 1
    assert detect_events(scores(p), CFG.model_copy(update={"smooth_frames": 3})) == []


def test_min_closed_frames_drops_short_runs():
    p = [0.1] * 5 + [0.9] + [0.1] * 5
    assert detect_events(scores(p), CFG.model_copy(update={"min_closed_frames": 2})) == []


def test_csv_and_summary(tmp_path):
    events = detect_events(scores([0.1] * 10 + [0.9] * 2 + [0.1] * 5), CFG)
    write_events_csv(events, tmp_path / "out" / "V.csv")
    lines = (tmp_path / "out" / "V.csv").read_text().splitlines()
    assert lines == ["video_id,subject,event_type,start_s,stop_s", "V,unknown,blink,0.4,0.4"]
    text = evaluation_summary(evaluate_events(events, events))
    assert "TOTAL" in text and "1.00" in text
