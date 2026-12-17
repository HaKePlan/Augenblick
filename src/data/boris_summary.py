"""
Readable summaries of a BORIS export and of the video ↔ observation matching,
for checking the data in a notebook: ``print(annotation_summary(ann))``.
"""

from collections import Counter

from src.shared import BorisAnnotations, VideoMatchReport


def annotation_summary(annotations: BorisAnnotations, only: set[str] | None = None) -> str:
    """Events per observation; with `only`, just those observations (e.g. the ones on disk)."""
    videos = [v for v in annotations.videos if only is None or v.video_id in only]
    per_video = Counter((e.video_id, e.event_type) for e in annotations.events)
    totals = Counter(e.event_type for e in annotations.events)
    lines = [
        f"Source: {annotations.source}",
        f"Observations in export: {len(annotations.videos)}  blinks={totals['blink']}  "
        f"not_visible={totals['not_visible']}  eyes_closed={totals['eyes_closed']}",
    ]
    if only is not None:
        lines.append(f"Showing the {len(videos)} observations with a video file:")
    for video in videos:
        duration = f"{video.media_duration_s:.0f} s" if video.media_duration_s else "?"
        fps = f"{video.fps:g} fps" if video.fps else "? fps"
        note = f"  [{video.description}]" if video.description else ""
        lines.append(
            f"  {video.video_id:32s} {video.subject:10s} {duration:>6s} {fps:>7s}"
            f"  blinks={per_video[(video.video_id, 'blink')]:3d}"
            f"  not_visible={per_video[(video.video_id, 'not_visible')]:3d}{note}"
        )
    lines.append(f"Issues: {len(annotations.issues)}")
    lines += [f"  [{i.sheet} row {i.row}] {i.message}" for i in annotations.issues[:50]]
    if len(annotations.issues) > 50:
        lines.append(f"  … {len(annotations.issues) - 50} more")
    return "\n".join(lines)


def match_summary(report: VideoMatchReport) -> str:
    """Which video files belong to which observation, and what is missing."""
    lines = [f"Video files matched to an observation: {len(report.matched)}"]
    lines += [f"  {m.video_id:32s} ← {m.path.rsplit('/', 1)[-1]}" for m in report.matched]
    lines.append(f"Video files without annotation: {len(report.unmatched_files)}")
    lines += [f"  {p.rsplit('/', 1)[-1]}" for p in report.unmatched_files]
    lines.append(f"Observations without video file: {len(report.missing_files)}")
    return "\n".join(lines)
