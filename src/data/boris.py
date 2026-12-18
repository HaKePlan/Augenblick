"""
Load eye events (blinks, not-visible and eyes-closed periods) from a BORIS Excel export.

Expected layout (one sheet per animal, see docs/context/annotation-format.md):

    Observation id | … | Subject | Behavior | Behavioral category | …
    | Behavior type | Start (s) | Stop (s) | Duration (s) | …

- "Behavior" holds the ethogram code (0.1 = blink, 0.2 = eyes not visible,
  0.3 = eyes closed; see LabelConfig).
- Numbers may be real numeric cells or text with a decimal comma ("9,667").
- POINT events (blinks) have "NA" as stop/duration.

Column headers are matched case-insensitively, ignoring spaces and
punctuation, so "Start (s)" and "start_s" both match. Every row that is
skipped or looks odd is recorded as a LoadIssue instead of failing silently.

For a printed summary of a real export see src/data/boris_summary.py.
"""

import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.shared import (
    BorisAnnotations,
    EventType,
    EyeEvent,
    LabelConfig,
    LoadIssue,
    Species,
    VideoInfo,
)

# Normalised header → our field. Exact matches only, so "behavior" does not
# accidentally match "behavioral category".
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "video_id": ("observationid",),
    "subject": ("subject",),
    "code": ("behavior", "behaviour", "behaviorcode", "behaviourcode"),
    "behavior_type": ("behaviortype", "behaviourtype"),
    "start": ("starts", "start"),
    "stop": ("stops", "stop"),
    "media_duration": ("mediadurations", "mediaduration"),
    "fps": ("fpsframes", "fps"),
    "description": ("description",),
}
_REQUIRED = ("video_id", "subject", "code", "behavior_type", "start", "stop")

_MISSING_TOKENS = {"", "na", "nan", "none"}


def _normalise_header(header: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(header).lower())


def normalise_code(value: object) -> str:
    """Behaviour code as a canonical string: 0.1, "0.1" and "0,1" → "0.1"."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g}"
    return str(value).strip().replace(",", ".")


def parse_number(value: object) -> float | None:
    """Parse a numeric cell that may be text with a decimal comma. NA → None."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return None if math.isnan(value) else float(value)
    text = str(value).strip()
    if text.lower() in _MISSING_TOKENS:
        return None
    return float(text.replace(",", "."))


def _resolve_columns(columns: list[object], sheet: str) -> dict[str, object]:
    """Map our field names to the sheet's actual column labels."""
    by_normalised = {_normalise_header(c): c for c in columns}
    resolved: dict[str, object] = {}
    for field, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in by_normalised:
                resolved[field] = by_normalised[alias]
                break
    missing = [f for f in _REQUIRED if f not in resolved]
    if missing:
        raise ValueError(
            f"Sheet {sheet!r}: could not find columns for {missing}. "
            f"Columns present: {[str(c) for c in columns]}"
        )
    return resolved


def _optional_number(row: pd.Series, cols: dict[str, object], field: str, issue) -> float | None:
    """Value of an optional numeric column, None if the column or value is absent."""
    if field not in cols:
        return None
    try:
        return parse_number(row[cols[field]])
    except ValueError:
        issue(f"unreadable {field} {row[cols[field]]!r}")
        return None


def _optional_text(row: pd.Series, cols: dict[str, object], field: str) -> str:
    if field not in cols:
        return ""
    value = row[cols[field]]
    text = "" if value is None else str(value).strip()
    return "" if text.lower() in _MISSING_TOKENS else text


def _load_sheet(
    df: pd.DataFrame, sheet: str, labels: LabelConfig
) -> tuple[list[EyeEvent], list[VideoInfo], list[LoadIssue]]:
    cols = _resolve_columns(list(df.columns), sheet)
    code_to_type: dict[str, EventType] = {
        normalise_code(labels.blink_code): "blink",
        normalise_code(labels.not_visible_code): "not_visible",
        normalise_code(labels.eyes_closed_code): "eyes_closed",
    }
    expected_kind = {"blink": "POINT", "not_visible": "STATE", "eyes_closed": "STATE"}

    events: list[EyeEvent] = []
    videos: dict[str, VideoInfo] = {}
    issues: list[LoadIssue] = []

    for index, row in df.iterrows():
        excel_row = int(index) + 2  # header is row 1, pandas index starts at 0

        def issue(message: str) -> None:
            issues.append(LoadIssue(sheet=sheet, row=excel_row, message=message))

        video_id = str(row[cols["video_id"]]).strip()
        subject = str(row[cols["subject"]]).strip()
        if not video_id or video_id.lower() in _MISSING_TOKENS:
            continue  # empty trailing rows

        if video_id not in videos:
            videos[video_id] = VideoInfo(
                video_id=video_id,
                subject=subject,
                sheet=sheet,
                media_duration_s=_optional_number(row, cols, "media_duration", issue),
                fps=_optional_number(row, cols, "fps", issue) or None,
                description=_optional_text(row, cols, "description"),
            )

        event_type = code_to_type.get(normalise_code(row[cols["code"]]))
        if event_type is None:
            continue  # other behaviours (social etc.) are not our concern

        try:
            start = parse_number(row[cols["start"]])
            stop = parse_number(row[cols["stop"]])
        except ValueError as err:
            issue(f"{event_type}: unreadable time ({err}); skipped")
            continue
        if start is None:
            issue(f"{event_type}: missing start time; skipped")
            continue

        kind = str(row[cols["behavior_type"]]).strip().upper()
        if kind != expected_kind[event_type]:
            issue(f"{event_type} has behavior type {kind!r}, expected {expected_kind[event_type]!r}")

        if event_type == "blink":
            if stop is not None and stop != start:
                issue(f"blink with stop {stop} != start {start}; using start")
            stop = start
        elif stop is None:
            issue(f"{event_type} without stop time; skipped")
            continue

        if stop < start:
            issue(f"{event_type}: stop {stop} < start {start}; skipped")
            continue

        events.append(
            EyeEvent(
                video_id=video_id,
                subject=subject,
                event_type=event_type,
                start_s=start,
                stop_s=stop,
            )
        )

    return events, list(videos.values()), issues


def load_boris_export(
    path: Path, labels: LabelConfig | None = None, species: Species | None = None
) -> BorisAnnotations:
    """Load blinks, not-visible and eyes-closed periods from all sheets of a BORIS export.

    Events are sorted by video and start time. Other behaviours are ignored.
    """
    labels = labels or LabelConfig()
    sheets: dict[str, pd.DataFrame] = pd.read_excel(path, sheet_name=None, dtype=object)

    events: list[EyeEvent] = []
    videos: list[VideoInfo] = []
    issues: list[LoadIssue] = []
    for sheet, df in sheets.items():
        sheet_events, sheet_videos, sheet_issues = _load_sheet(df, sheet, labels)
        events += sheet_events
        videos += [v.model_copy(update={"species": species}) for v in sheet_videos]
        issues += sheet_issues

    duplicates = [v for v, n in Counter(v.video_id for v in videos).items() if n > 1]
    for video_id in duplicates:
        issues.append(LoadIssue(sheet="*", row=0, message=f"video {video_id!r} appears on several sheets"))

    events.sort(key=lambda e: (e.video_id, e.start_s, e.event_type))
    return BorisAnnotations(
        source=str(path), events=tuple(events), videos=tuple(videos), issues=tuple(issues)
    )


def time_to_frame(t_s: float, fps: float) -> int:
    """Frame index for a timestamp: round(t × fps)."""
    return round(t_s * fps)
