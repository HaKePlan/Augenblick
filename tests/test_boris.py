"""Tests for the BORIS loader, on a synthetic export shaped like the real one."""

import pandas as pd
import pytest

from src.data import load_boris_export, normalise_code, parse_number, time_to_frame

# Column layout of the real chimpanzee export (Blinks_Tests_Chimpanzees_DataExport.xlsx).
COLUMNS = [
    "Observation id", "Description", "Total duration", "Media duration (s)",
    "FPS (frame/s)", "Subject", "Observation duration by subject by observation",
    "Behavior", "Behavioral category", "Behavior type",
    "Start (s)", "Stop (s)", "Duration (s)", "Comment start", "Comment stop",
]


def _row(video, subject, code, category, kind, start, stop, duration="NA", description=None):
    return [video, description, 484.032, 484, 25, subject, 20.0, code, category, kind,
            start, stop, duration, None, None]


@pytest.fixture
def export(tmp_path):
    """Two sheets: numeric cells on one, decimal-comma text on the other."""
    numeric = pd.DataFrame(
        [
            _row("Ana_V1", "Ana", 0.2, "Eyes", "STATE", 0, 0.88, 0.88, description="Camera bad positioned"),
            _row("Ana_V1", "Ana", 0.3, "Eyes", "STATE", 7.333, 7.6, 0.267),
            _row("Ana_V1", "Ana", 0.4, "Stimuli", "STATE", 20.0, 28.0, 8.0),
            _row("Ana_V1", "Ana", 0.1, "Eyes", "POINT", 9.667, 9.667),
            _row("Ana_V1", "Ana", 4.5, "Solitary Positive Behaviour", "STATE", 0, 186.867, 186.867),
            _row("Ana_V1", "Ana", 0.1, "Eyes", "POINT", 12.067, "NA"),
            _row("Ana_V2", "Ana", 0.1, "Eyes", "POINT", 1.0, 1.0),
        ],
        columns=COLUMNS,
    )
    text = pd.DataFrame(
        [
            _row("Bo_V1", "Bo", "0,1", "Eyes", "POINT", "37,133", "37,133"),
            _row("Bo_V1", "Bo", "0,3", "Eyes", "STATE", "13,733", "22,267", "8,534"),
            _row("Bo_V1", "Bo", "0,2", "Eyes", "STATE", "40,133", "NA"),     # no stop → skipped
            _row("Bo_V1", "Bo", "0,2", "Eyes", "STATE", "60,0", "61,5", "1,5"),
            _row("Bo_V1", "Bo", "0,1", "Eyes", "STATE", "50,0", "50,0"),      # wrong type → kept + issue
            _row("Bo_V1", "Bo", "0,1", "Eyes", "POINT", "NA", "NA"),          # no start → skipped
        ],
        columns=COLUMNS,
    )
    path = tmp_path / "export.xlsx"
    with pd.ExcelWriter(path) as writer:
        numeric.to_excel(writer, sheet_name="Ana_DataExport_Behaviour", index=False)
        text.to_excel(writer, sheet_name="Bo_DataExport_Behaviour", index=False)
    return path


def test_maps_codes_to_event_types(export):
    result = load_boris_export(export)
    by_type = {kind: [e for e in result.events if e.event_type == kind]
               for kind in ("blink", "not_visible", "eyes_closed")}
    assert len(by_type["blink"]) == 5        # 3 Ana + 2 Bo (incl. the wrong-type one)
    assert len(by_type["not_visible"]) == 2  # 0.2: one per sheet; the one without stop is skipped
    assert len(by_type["eyes_closed"]) == 2  # 0.3: one per sheet
    assert len(result.events) == 9           # stimulus (0.4) and social codes ignored


def test_decimal_comma_and_numeric_cells_give_same_values(export):
    result = load_boris_export(export)
    bo_closed = next(e for e in result.events if e.video_id == "Bo_V1" and e.event_type == "eyes_closed")
    assert bo_closed.start_s == pytest.approx(13.733)
    assert bo_closed.stop_s == pytest.approx(22.267)
    ana_blink = next(e for e in result.events if e.video_id == "Ana_V1" and e.event_type == "blink")
    assert ana_blink.start_s == pytest.approx(9.667)


def test_blink_is_a_point_even_with_na_stop(export):
    result = load_boris_export(export)
    blink = next(e for e in result.events if e.start_s == pytest.approx(12.067))
    assert blink.stop_s == blink.start_s


def test_problems_are_reported_with_location(export):
    issues = load_boris_export(export).issues
    messages = [(i.sheet, i.row, i.message) for i in issues]
    assert len(issues) == 3
    assert any(sheet.startswith("Bo") and row == 4 and "without stop" in msg for sheet, row, msg in messages)
    assert any(row == 6 and "expected 'POINT'" in msg for _, row, msg in messages)
    assert any(row == 7 and "missing start" in msg for _, row, msg in messages)


def test_videos_and_sorting(export):
    result = load_boris_export(export)
    assert [v.video_id for v in result.videos] == ["Ana_V1", "Ana_V2", "Bo_V1"]
    assert result.videos[0].media_duration_s == 484
    assert result.videos[0].fps == 25
    assert result.videos[0].description == "Camera bad positioned"
    assert result.videos[1].description == ""
    keys = [(e.video_id, e.start_s) for e in result.events]
    assert keys == sorted(keys)


def test_missing_column_names_what_was_found(tmp_path):
    path = tmp_path / "bad.xlsx"
    pd.DataFrame({"Observation id": ["v"], "Subject": ["s"]}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="could not find columns"):
        load_boris_export(path)


@pytest.mark.parametrize("value, expected", [(0.1, "0.1"), ("0,1", "0.1"), (" 0.2 ", "0.2"), (4, "4")])
def test_normalise_code(value, expected):
    assert normalise_code(value) == expected


@pytest.mark.parametrize("value, expected", [("9,667", 9.667), (9.667, 9.667), ("NA", None), (float("nan"), None)])
def test_parse_number(value, expected):
    assert parse_number(value) == expected


def test_time_to_frame():
    assert time_to_frame(9.667, 30) == 290
    assert time_to_frame(0.0, 30) == 0
