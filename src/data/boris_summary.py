"""
Print a summary of a BORIS export: events per video, load issues and,
optionally, which video files on disk belong to which observation.

    python -m src.data.boris_summary EXPORT.xlsx [--project X.boris --videos DIR]

Without arguments the paths come from BLINK_ANNOTATION_FILE,
BLINK_BORIS_PROJECT and BLINK_VIDEO_DIR.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from src.data.boris import load_boris_export
from src.data.boris_project import find_videos, load_media_map, match_videos
from src.shared import BorisAnnotations, SourceConfig, VideoMatchReport


def print_summary(annotations: BorisAnnotations, only: set[str] | None = None) -> None:
    """Events per video; with `only`, just those videos (e.g. the ones on disk)."""
    videos = [v for v in annotations.videos if only is None or v.video_id in only]
    per_video = Counter((e.video_id, e.event_type) for e in annotations.events)
    totals = Counter(e.event_type for e in annotations.events)
    print(f"Source: {annotations.source}")
    print(f"Observations in export: {len(annotations.videos)}  "
          f"blinks={totals['blink']}  not_visible={totals['not_visible']}  "
          f"eyes_closed={totals['eyes_closed']}")
    if only is not None:
        print(f"Showing the {len(videos)} observations with a video file:")
    for video in videos:
        duration = f"{video.media_duration_s:.0f} s" if video.media_duration_s else "?"
        fps = f"{video.fps:g} fps" if video.fps else "? fps"
        note = f"  [{video.description}]" if video.description else ""
        print(
            f"  {video.video_id:32s} {video.subject:10s} {duration:>6s} {fps:>7s}"
            f"  blinks={per_video[(video.video_id, 'blink')]:3d}"
            f"  not_visible={per_video[(video.video_id, 'not_visible')]:3d}{note}"
        )
    print(f"Issues: {len(annotations.issues)}")
    for item in annotations.issues[:50]:
        print(f"  [{item.sheet} row {item.row}] {item.message}")
    if len(annotations.issues) > 50:
        print(f"  … {len(annotations.issues) - 50} more")


def print_matches(report: VideoMatchReport) -> None:
    print(f"Video files matched to an observation: {len(report.matched)}")
    for match in report.matched:
        print(f"  {match.video_id:32s} ← {Path(match.path).name}")
    print(f"Video files without annotation: {len(report.unmatched_files)}")
    for path in report.unmatched_files:
        print(f"  {Path(path).name}")
    print(f"Observations without video file: {len(report.missing_files)}")


def main(argv: list[str] | None = None) -> None:
    source = SourceConfig()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("export", nargs="?", type=Path, default=source.annotation_file)
    parser.add_argument("--project", type=Path, default=source.boris_project)
    parser.add_argument("--videos", type=Path, default=source.video_dir)
    args = parser.parse_args(argv)
    if args.export is None:
        sys.exit("no export given and BLINK_ANNOTATION_FILE is not set")

    annotations = load_boris_export(args.export)
    if args.project and args.videos:
        report = match_videos(find_videos(args.videos), load_media_map(args.project))
        print_summary(annotations, only={m.video_id for m in report.matched})
        print()
        print_matches(report)
    else:
        print_summary(annotations)


if __name__ == "__main__":
    main()
