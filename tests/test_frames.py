"""Tests for frame selection (no videos needed)."""

from collections import Counter

import pytest

from src.data.frames import build_manifest, select_frames
from src.shared import EyeEvent, FrameConfig, SplitAssignment, SplitTable, VideoInfo

FPS = 25.0


def vid(video_id="V1", duration=40.0):
    return VideoInfo(video_id=video_id, subject="A", sheet="s", media_duration_s=duration, fps=FPS)


def blink(t, video_id="V1"):
    return EyeEvent(video_id=video_id, subject="A", event_type="blink", start_s=t, stop_s=t)


def hidden(start, stop, kind="not_visible", video_id="V1"):
    return EyeEvent(video_id=video_id, subject="A", event_type=kind, start_s=start, stop_s=stop)


def by_label(samples):
    out = {}
    for s in samples:
        out.setdefault(s.label, []).append(s.frame)
    return out


def test_closed_and_transition_around_blink():
    samples = select_frames(vid(), [blink(10.0)], "train", FPS)
    labels = by_label(samples)
    assert labels["closed"] == [249, 250, 251]
    assert labels["transition"] == [247, 248, 252, 253]
    offsets = {s.frame: s.blink_offset for s in samples if s.label == "closed"}
    assert offsets == {249: -1, 250: 0, 251: 1}


def test_open_frames_keep_distance_from_blinks_and_hidden_periods():
    events = [blink(10.0), blink(20.0), hidden(0, 1.0), hidden(30.0, 32.0)]
    samples = select_frames(vid(), events, "train", FPS)
    opened = by_label(samples)["open"]
    for f in opened:
        assert all(abs(f - b) >= 12.5 for b in (250, 500))        # 0.5 s from blinks
        assert not (0 <= f <= 25 + 5) and not (750 - 5 <= f <= 800 + 5)  # 0.2 s margin
    assert all(b - a >= 12 for a, b in zip(opened, opened[1:]))  # spacing


def test_open_count_balances_closed():
    events = [blink(t) for t in (5.0, 10.0, 15.0, 20.0)]
    counts = Counter(s.label for s in select_frames(vid(), events, "train", FPS))
    assert counts["closed"] == 12
    assert counts["open"] == 12 + 1  # 3 per blink + 1 per video


def test_blink_free_clip_still_gives_some_open_frames():
    counts = Counter(s.label for s in select_frames(vid(), [], "train", FPS))
    assert counts == {"open": 1}


def test_not_visible_inside_period_without_edges():
    samples = select_frames(vid(), [hidden(5.0, 8.0)], "train", FPS)
    nv = by_label(samples)["not_visible"]
    assert len(nv) == 2
    assert all(125 + 2 <= f <= 200 - 2 for f in nv)


def test_eyes_closed_periods_are_not_used_as_open():
    samples = select_frames(vid(duration=10.0), [hidden(0.0, 9.0, kind="eyes_closed")], "train", FPS)
    assert "open" not in by_label(samples) or all(f > 9.2 * FPS for f in by_label(samples)["open"])


def test_overlap_closed_wins_over_transition():
    # blinks 2 frames apart: frame 252 is +2 of the first and 0 of the second
    samples = select_frames(vid(), [blink(10.0), blink(10.08)], "train", FPS)
    labels = {s.frame: s.label for s in samples}
    assert labels[252] == "closed"


def test_frames_stay_inside_the_video():
    samples = select_frames(vid(duration=2.0), [blink(0.0), blink(1.99)], "train", FPS)
    assert all(0 <= s.frame < 50 for s in samples)


def test_deterministic():
    events = [blink(10.0), hidden(20.0, 25.0)]
    assert select_frames(vid(), events, "train", FPS) == select_frames(vid(), events, "train", FPS)


def test_missing_duration_is_an_error():
    with pytest.raises(ValueError):
        select_frames(VideoInfo(video_id="V1", subject="A", sheet="s"), [], "train", FPS)


def test_manifest_uses_split_and_skips_unassigned_videos():
    table = SplitTable(
        salt="x", val_fraction=0.15, test_fraction=0.15,
        assignments=(SplitAssignment(video_id="V1", subject="A", session="A_d", split="test"),),
    )
    manifest = build_manifest([vid("V1"), vid("V2")], [blink(10.0)], table, FPS, FrameConfig())
    assert {s.video_id for s in manifest.samples} == {"V1"}
    assert {s.split for s in manifest.samples} == {"test"}
    assert manifest.config["closed_offsets"] == [-1, 0, 1]
