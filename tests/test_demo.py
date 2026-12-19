"""Tests for the demo videos (synthetic scores and a tiny synthetic video)."""

import cv2
import numpy as np
import pytest

from src.evaluation import classify_events, demo_still, highlight_clips, render_demo, render_highlights
from src.evaluation.demo import H, STRIP_H, W, _Strip
from src.shared import (BlinkConfig, BorisAnnotations, CropConfig, DemoConfig, EvalConfig, EyeEvent,
                        VideoScores)

FPS = 25.0
N = 125   # 5 s


def ev(kind, start, stop=None, video="V"):
    return EyeEvent(video_id=video, subject="A", event_type=kind, start_s=start,
                    stop_s=start if stop is None else stop)


ANN = BorisAnnotations(
    source="x",
    events=(ev("blink", 1.0), ev("blink", 2.0), ev("blink", 3.0), ev("not_visible", 2.9, 3.5),
            ev("blink", 1.0, video="OTHER")),
    videos=(), issues=(),
)
DETECTED = [ev("blink", 1.04), ev("blink", 3.1), ev("blink", 4.2)]


def scores(boxes=True):
    p_closed = [0.05] * N
    for f in (25, 26, 77, 105):          # blinks at 1.0 s, 3.08 s, 4.2 s
        p_closed[f] = 0.9
    p_closed[60] = None                   # one frame without a face
    box = [None if p is None else (10.0, 5.0, 54.0, 45.0) for p in p_closed]
    eye = [None if p is None else (20.0, 15.0, 44.0, 23.0) for p in p_closed]
    return VideoScores(
        video_id="V", run_id="r", fps=FPS, stride=1, min_eye_confidence=0.0, crop_config=CropConfig(),
        face_score=tuple(None if p is None else 0.9 for p in p_closed),
        p_open=tuple(None if p is None else round(1 - p, 3) for p in p_closed),
        p_closed=tuple(p_closed),
        p_not_visible=tuple(None if p is None else 0.0 for p in p_closed),
        face_box=tuple(box) if boxes else (), eye_box=tuple(eye) if boxes else (),
    )


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    for i in range(N):
        writer.write(np.full((48, 64, 3), 2 * i % 255, np.uint8))
    writer.release()
    return path


def count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    return n


def test_classify_events_like_the_evaluation():
    events = classify_events("V", ANN, DETECTED, EvalConfig(tolerance_s=0.1))
    got = [(e.source, e.time_s, e.status) for e in events]
    assert got == [("boris", 1.0, "found"), ("model", 1.04, "found"), ("boris", 2.0, "missed"),
                   ("boris", 3.0, "not_scored"), ("model", 3.1, "not_scored"), ("model", 4.2, "false_alarm")]
    assert events[0].partner_s == 1.04 and events[1].partner_s == 1.0


def test_strip_window_is_centred_on_now_and_stays_inside():
    s = scores()
    events = classify_events("V", ANN, DETECTED, EvalConfig())
    strip = _Strip(s, ANN, DETECTED, events, BlinkConfig(), DemoConfig(window_s=2.0))
    assert strip.x(1.0) - strip.x(0.0) == W // 4                      # ± 2 s over the full width
    for t in (0.0, 2.5, N / FPS):
        assert strip.window(t).shape == (STRIP_H, W, 3)


def test_highlight_clips_pick_found_and_all_errors():
    events = classify_events("V", ANN, DETECTED, EvalConfig())
    clips = highlight_clips(events, scores(), DemoConfig(n_found_clips=10, clip_pad_s=0.5))
    statuses = [[e.status for e in es] for _, _, es in clips]
    assert statuses == [["found"], ["missed"], ["false_alarm"]]       # not_scored never shown
    assert clips[0][:2] == (13, 37)                 # frame 25 ± 12 (0.5 s · 25 fps, rounded)
    merged = highlight_clips(events, scores(), DemoConfig(clip_pad_s=0.6))   # ± 15 frames: 1.0 s and 2.0 s overlap
    assert [[e.status for e in es] for _, _, es in merged] == [["found", "missed"], ["false_alarm"]]


def test_render_demo_and_highlights_end_to_end(video, tmp_path):
    s, demo = scores(), DemoConfig(out_width=640, title_s=0.2, slowmo_factor=0.5)
    args = (video, s, ANN, DETECTED, BlinkConfig(), EvalConfig(), demo)
    full = render_demo(*args, tmp_path / "full.mp4")
    assert count_frames(full) == N
    reel = render_highlights(*args, tmp_path / "reel.mp4")
    cards = 2 * 5 + 3 * 5                     # intro card (2 × title) + one card per clip, 5 frames each
    assert count_frames(reel) == cards + 2 * (25 + 25 + 25)   # 3 clips of 2×12+1 frames, each shown twice
    mtime = full.stat().st_mtime
    render_demo(*args, tmp_path / "full.mp4")                  # exists → skipped
    assert full.stat().st_mtime == mtime
    assert not list(tmp_path.glob("*.part.mp4"))              # temp files removed after the re-encode
    still = demo_still(*args)
    assert still.shape == (H, W, 3)


def test_needs_boxes(video, tmp_path):
    with pytest.raises(ValueError, match="no boxes"):
        render_demo(video, scores(boxes=False), ANN, DETECTED, BlinkConfig(), EvalConfig(), DemoConfig(),
                    tmp_path / "x.mp4")


def test_missing_video_writes_nothing(tmp_path):
    args = (tmp_path / "missing.avi", scores(), ANN, DETECTED, BlinkConfig(), EvalConfig(), DemoConfig(out_width=640))
    with pytest.raises(FileNotFoundError):
        render_demo(*args, tmp_path / "full.mp4")
    with pytest.raises(FileNotFoundError):
        render_highlights(*args, tmp_path / "reel.mp4")
    assert list(tmp_path.glob("*.mp4")) == []           # no broken file that a later run would skip


def test_unreadable_video_writes_nothing(tmp_path):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not a video")
    args = (bad, scores(), ANN, DETECTED, BlinkConfig(), EvalConfig(), DemoConfig(out_width=640))
    with pytest.raises((FileNotFoundError, RuntimeError)):
        render_highlights(*args, tmp_path / "reel.mp4")
    assert list(tmp_path.glob("*.mp4")) == []


def test_degenerate_eye_box_shows_no_face_instead_of_crashing(video):
    from src.evaluation.demo import _Strip, compose_frame
    s = scores().model_copy(update={"eye_box": tuple((30.0, 20.0, 30.4, 20.2) for _ in range(N))})
    events = classify_events("V", ANN, DETECTED, EvalConfig())
    strip = _Strip(s, ANN, DETECTED, events, BlinkConfig(), DemoConfig())
    image = np.zeros((48, 64, 3), np.uint8)
    assert compose_frame(image, 10, s, strip, events, DemoConfig()).shape == (H, W, 3)
