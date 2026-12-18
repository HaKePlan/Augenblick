"""
Load several BORIS sources (one export + project per species) as one dataset.

Notebook usage:
    annotations, media_map = load_annotations([
        AnnotationSource(export=..., project=..., species="chimpanzee"),
        AnnotationSource(export=..., project=..., species="orangutan"),
    ])
"""

from collections.abc import Sequence

from src.data.boris import load_boris_export
from src.data.boris_project import load_media_map
from src.shared import AnnotationSource, BorisAnnotations, LabelConfig, LoadIssue


def load_annotations(
    sources: Sequence[AnnotationSource], labels: LabelConfig | None = None
) -> tuple[BorisAnnotations, dict[str, list[str]]]:
    """Merged annotations (species set per observation) and merged media map.

    Each export is paired with its own .boris project: media entries are taken
    only for the observations in that export, and only from that project. An
    exported observation missing from its project becomes a LoadIssue (many of
    them usually mean the export and project were paired wrongly).

    Raises if an observation id occurs in two sources, or a subject name under
    two species: sessions are keyed by subject + date, so either clash would
    silently mix videos or sessions.
    """
    if not sources:
        raise ValueError("no annotation sources given")

    parts = []
    media_map: dict[str, list[str]] = {}
    issues = []
    source_of: dict[str, str] = {}
    for source in sources:
        part = load_boris_export(source.export, labels, source.species)
        project_media = load_media_map(source.project)
        video_ids = {v.video_id for v in part.videos}   # duplicates within one export stay LoadIssues
        for video_id in sorted(video_ids):
            if video_id in source_of:
                raise ValueError(
                    f"observation {video_id!r} appears in {source_of[video_id]} and {part.source}"
                )
            source_of[video_id] = part.source
            if video_id in project_media:
                media_map[video_id] = project_media[video_id]
            else:
                issues.append(LoadIssue(
                    sheet=source.project.name, row=0,
                    message=f"observation {video_id!r} is not in its .boris project",
                ))
        parts.append(part)
        issues.extend(part.issues)

    species_of: dict[str, str] = {}
    for part in parts:
        for video in part.videos:
            known = species_of.setdefault(video.subject, video.species)
            if known != video.species:
                raise ValueError(
                    f"subject {video.subject!r} appears as {known} and as {video.species}; "
                    "subject names must be unique across species"
                )

    merged = BorisAnnotations(
        source=" + ".join(p.source for p in parts),
        events=tuple(sorted((e for p in parts for e in p.events),
                            key=lambda e: (e.video_id, e.start_s, e.event_type))),
        videos=tuple(v for p in parts for v in p.videos),
        issues=tuple(issues),
    )
    return merged, media_map


def species_by_video(annotations: BorisAnnotations) -> dict[str, str | None]:
    """video_id → species, e.g. to label predictions or split results by species."""
    return {v.video_id: v.species for v in annotations.videos}
