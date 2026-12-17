"""
Print a summary of a BORIS export: videos, blink/closed counts, load issues.

    python -m src.data.boris_summary /path/to/export.xlsx
    python -m src.data.boris_summary          # uses BLINK_ANNOTATION_FILE
"""

import sys
from collections import Counter
from pathlib import Path

from src.data.boris import load_boris_export
from src.shared import BorisAnnotations, SourceConfig


def print_summary(annotations: BorisAnnotations) -> None:
    print(f"Source: {annotations.source}")
    print(f"Videos: {len(annotations.videos)}")
    per_video = Counter((e.video_id, e.event_type) for e in annotations.events)
    for video in annotations.videos:
        blinks = per_video[(video.video_id, "blink")]
        closed = per_video[(video.video_id, "eyes_closed")]
        duration = f"{video.media_duration_s:.0f} s" if video.media_duration_s else "?"
        print(f"  {video.video_id:40s} {video.subject:12s} {duration:>7s}  blinks={blinks:4d}  closed={closed:4d}")
    print(f"Issues: {len(annotations.issues)}")
    for item in annotations.issues[:50]:
        print(f"  [{item.sheet} row {item.row}] {item.message}")
    if len(annotations.issues) > 50:
        print(f"  … {len(annotations.issues) - 50} more")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: python -m src.data.boris [export.xlsx]")
    export = Path(sys.argv[1]) if len(sys.argv) == 2 else SourceConfig().annotation_file
    if export is None:
        sys.exit("no file given and BLINK_ANNOTATION_FILE is not set")
    print_summary(load_boris_export(export))
