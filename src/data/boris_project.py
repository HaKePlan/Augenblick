"""
Link video files on disk to BORIS observations via the BORIS project file.

The .boris project is JSON. Each observation lists the media file(s) it was
coded on, as absolute paths on the annotator's machine (Windows paths):

    observations["Obaye_MakalaH1-9"]["file"]["1"]
        == ["C:/Users/.../Obaye_Ape/Obaye_MakalaH1-9_01.02.21_Cam.mp4"]

The file names carry extra parts (date, "_Cam") that the observation id does
not, so we match on the file basename, case-insensitively. Only media player
"1" is used; the researchers' projects have one video per observation.
"""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path, PureWindowsPath

from src.shared import VIDEO_ALIASES, VideoMatch, VideoMatchReport

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".mts")


def _basename(path: str) -> str:
    # PureWindowsPath splits on both "\\" and "/", so it handles either style.
    return PureWindowsPath(path).name


def load_media_map(project_path: Path) -> dict[str, list[str]]:
    """Observation id → basenames of the media files it was coded on."""
    project = json.loads(Path(project_path).read_text(encoding="utf-8"))
    media: dict[str, list[str]] = {}
    for obs_id, observation in project.get("observations", {}).items():
        files = observation.get("file", {}).get("1", [])
        media[obs_id] = [_basename(p) for p in files]
    return media


def find_videos(video_dir: Path) -> list[Path]:
    """All video files directly in video_dir, sorted by name."""
    return sorted(
        p for p in Path(video_dir).iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith(".")
    )


def match_videos(
    videos: Iterable[Path],
    media_map: dict[str, list[str]],
    aliases: Mapping[str, str] = VIDEO_ALIASES,
) -> VideoMatchReport:
    """Link each video file to the observation that references its basename.

    aliases: name on disk → name in the .boris project, for known renamed files.
    """
    project_name = {disk.lower(): name.lower() for disk, name in aliases.items()}
    by_name: dict[str, str] = {}
    for obs_id, names in media_map.items():
        for name in names:
            by_name[name.lower()] = obs_id

    matched: list[VideoMatch] = []
    unmatched: list[str] = []
    found_names: set[str] = set()
    for video in sorted(videos):
        name = project_name.get(video.name.lower(), video.name.lower())
        found_names.add(name)
        obs_id = by_name.get(name)
        if obs_id is None:
            unmatched.append(str(video))
        else:
            matched.append(VideoMatch(video_id=obs_id, path=str(video)))

    missing = sorted(
        obs_id for obs_id, names in media_map.items()
        if not any(n.lower() in found_names for n in names)
    )
    return VideoMatchReport(
        matched=tuple(matched), unmatched_files=tuple(unmatched), missing_files=tuple(missing)
    )
