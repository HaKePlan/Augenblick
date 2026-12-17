"""Smoke tests for configuration and schemas."""

import pytest
from pydantic import ValidationError

from src.shared import ROOT, EyeEvent, LabelConfig


def test_root_is_anchored_on_marker():
    assert (ROOT / "pytest.ini").exists()


def test_label_defaults():
    cfg = LabelConfig()
    assert cfg.blink_code == "0.1"
    assert cfg.not_visible_code == "0.2"
    assert cfg.eyes_closed_code == "0.3"
    assert cfg.expected_fps == 25.0


def test_eye_event_rejects_stop_before_start():
    with pytest.raises(ValidationError):
        EyeEvent(video_id="v1", subject="a", event_type="eyes_closed", start_s=2.0, stop_s=1.0)


def test_eye_event_is_frozen():
    ev = EyeEvent(video_id="v1", subject="a", event_type="blink", start_s=1.0, stop_s=1.0)
    with pytest.raises(ValidationError):
        ev.start_s = 3.0
