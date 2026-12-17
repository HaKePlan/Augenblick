"""
Select which video frames become images, and with which label.

Pure bookkeeping: works on annotations and the split only, never opens a
video. Rules (settings in FrameConfig):

- closed:      annotated blink frame + closed_offsets (default −1, 0, +1)
- transition:  blink frame + transition_offsets (±2, ±3). Half-closed frames;
               not for training, kept to inspect how the model reacts to them.
- open:        at least open_min_distance_s from every blink and open_margin_s
               away from not-visible / eyes-closed periods. About
               open_per_blink × blinks + open_per_video per clip, spaced at
               least open_min_spacing frames apart (neighbours are near-copies).
- not_visible: inside annotated not-visible periods, edges skipped,
               up to not_visible_per_period per period.

Where several frames are candidates, they are picked in a fixed order given by
a salted SHA-256 hash, so the selection is reproducible without `random`.
A frame that falls into two categories keeps the most specific one
(closed > transition > not_visible; open is only chosen from free frames).
"""

from collections.abc import Iterable, Sequence

from src.data.boris import time_to_frame
from src.data.split import hash_unit
from src.shared import (
    EyeEvent,
    FrameConfig,
    FrameLabel,
    FrameManifest,
    FrameSample,
    SplitTable,
    VideoInfo,
)

_SALT = "blink-frames-v1"


def _pick_spaced(candidates: Iterable[int], k: int, min_spacing: int, key: str) -> list[int]:
    """Up to k frames from candidates, in hash order, at least min_spacing apart."""
    order = sorted(candidates, key=lambda f: hash_unit(f"{key}:{f}", _SALT))
    chosen: list[int] = []
    for frame in order:
        if len(chosen) >= k:
            break
        if all(abs(frame - c) >= min_spacing for c in chosen):
            chosen.append(frame)
    return sorted(chosen)


def select_frames(
    video: VideoInfo,
    events: Sequence[EyeEvent],
    split: str,
    fps: float,
    config: FrameConfig | None = None,
) -> list[FrameSample]:
    """Labelled frames for one video (events must belong to this video)."""
    config = config or FrameConfig()
    if video.media_duration_s is None:
        raise ValueError(f"{video.video_id}: media duration unknown, can't bound frames")
    n_frames = int(video.media_duration_s * fps)

    blinks = sorted(time_to_frame(e.start_s, fps) for e in events if e.event_type == "blink")
    hidden = [  # periods where the eye state is not "open and visible"
        (time_to_frame(e.start_s, fps), time_to_frame(e.stop_s, fps), e.event_type)
        for e in events
        if e.event_type in ("not_visible", "eyes_closed")
    ]

    labels: dict[int, tuple[FrameLabel, int | None]] = {}

    def put(frame: int, label: FrameLabel, offset: int | None = None) -> None:
        if 0 <= frame < n_frames and frame not in labels:
            labels[frame] = (label, offset)

    # 1. closed and transition frames around each blink (closed wins on overlap)
    for blink in blinks:
        for offset in config.closed_offsets:
            put(blink + offset, "closed", offset)
    for blink in blinks:
        for offset in config.transition_offsets:
            put(blink + offset, "transition", offset)

    # 2. not-visible frames, edges skipped
    for start, stop, kind in hidden:
        if kind != "not_visible":
            continue
        inner = range(start + config.not_visible_edge, stop - config.not_visible_edge + 1)
        for frame in _pick_spaced(
            (f for f in inner if f not in labels),
            config.not_visible_per_period,
            config.not_visible_min_spacing,
            f"{video.video_id}:nv:{start}",
        ):
            put(frame, "not_visible")

    # 3. open frames from what's left
    min_blink_gap = round(config.open_min_distance_s * fps)
    margin = round(config.open_margin_s * fps)

    def is_free(frame: int) -> bool:
        if frame in labels:
            return False
        if any(abs(frame - b) < min_blink_gap for b in blinks):
            return False
        return not any(start - margin <= frame <= stop + margin for start, stop, _ in hidden)

    n_open = round(config.open_per_blink * len(blinks)) + config.open_per_video
    for frame in _pick_spaced(
        (f for f in range(n_frames) if is_free(f)),
        n_open,
        config.open_min_spacing,
        f"{video.video_id}:open",
    ):
        put(frame, "open")

    return [
        FrameSample(
            video_id=video.video_id,
            subject=video.subject,
            split=split,
            frame=frame,
            time_s=round(frame / fps, 4),
            label=label,
            blink_offset=offset,
        )
        for frame, (label, offset) in sorted(labels.items())
    ]


def build_manifest(
    videos: Iterable[VideoInfo],
    events: Iterable[EyeEvent],
    split_table: SplitTable,
    default_fps: float,
    config: FrameConfig | None = None,
) -> FrameManifest:
    """Frame samples for every video that has a split assignment."""
    config = config or FrameConfig()
    split_of = {a.video_id: a.split for a in split_table.assignments}
    events_of: dict[str, list[EyeEvent]] = {}
    for event in events:
        events_of.setdefault(event.video_id, []).append(event)

    samples: list[FrameSample] = []
    for video in sorted(videos, key=lambda v: v.video_id):
        if video.video_id not in split_of:
            continue
        samples += select_frames(
            video,
            events_of.get(video.video_id, []),
            split_of[video.video_id],
            video.fps or default_fps,
            config,
        )
    return FrameManifest(config=config.model_dump(), samples=tuple(samples))
