"""Tests for loading several BORIS sources (one per species) as one dataset."""

import json

import pandas as pd
import pytest

from src.data import load_annotations
from src.shared import AnnotationSource
from tests.test_boris import COLUMNS, _row


def _source(tmp_path, name, species, rows, observations):
    export = tmp_path / f"{name}.xlsx"
    pd.DataFrame(rows, columns=COLUMNS).to_excel(export, sheet_name=f"{name}_Behaviour", index=False)
    project = tmp_path / f"{name}.boris"
    project.write_text(json.dumps({"observations": {
        obs: {"file": {"1": [f"C:/x/{obs}_01.02.21_Cam.mp4"]}} for obs in observations
    }}), encoding="utf-8")
    return AnnotationSource(export=export, project=project, species=species)


@pytest.fixture
def chimps(tmp_path):
    return _source(tmp_path, "chimps", "chimpanzee",
                   [_row("Ana_V1", "Ana", 0.1, "Eyes", "POINT", 1.0, 1.0)], ["Ana_V1"])


@pytest.fixture
def orangs(tmp_path):
    return _source(tmp_path, "orangs", "orangutan",
                   [_row("Bagus_V1", "Bagus", 0.1, "Eyes", "POINT", 2.0, 2.0),
                    _row("Bagus_V1", "Bagus", 0.1, "Eyes", "POINT", 3.0, 3.0)], ["Bagus_V1"])


def test_merges_events_videos_and_media(chimps, orangs):
    annotations, media_map = load_annotations([chimps, orangs])
    assert {v.video_id: v.species for v in annotations.videos} == {
        "Ana_V1": "chimpanzee", "Bagus_V1": "orangutan"}
    assert len(annotations.events) == 3
    assert set(media_map) == {"Ana_V1", "Bagus_V1"}


def test_duplicate_observation_ids_are_rejected(tmp_path, chimps):
    twin = _source(tmp_path, "twin", "orangutan",
                   [_row("Ana_V1", "Ana", 0.1, "Eyes", "POINT", 5.0, 5.0)], ["Other"])
    with pytest.raises(ValueError, match="Ana_V1"):
        load_annotations([chimps, twin])


def test_needs_at_least_one_source():
    with pytest.raises(ValueError):
        load_annotations([])


def test_media_only_from_own_project_missing_is_an_issue(tmp_path, chimps):
    # orangutan project lacks Bagus_V2 but has a stray entry that also sits in no export
    orangs = _source(tmp_path, "orangs", "orangutan",
                     [_row("Bagus_V1", "Bagus", 0.1, "Eyes", "POINT", 2.0, 2.0),
                      _row("Bagus_V2", "Bagus", 0.1, "Eyes", "POINT", 2.0, 2.0)],
                     ["Bagus_V1", "Stray"])
    annotations, media_map = load_annotations([chimps, orangs])
    assert set(media_map) == {"Ana_V1", "Bagus_V1"}
    assert [i.message for i in annotations.issues] == ["observation 'Bagus_V2' is not in its .boris project"]


def test_same_unannotated_entry_in_both_projects_is_fine(tmp_path):
    a = _source(tmp_path, "a", "chimpanzee", [_row("Ana_V1", "Ana", 0.1, "Eyes", "POINT", 1.0, 1.0)],
                ["Ana_V1", "Template"])
    b = _source(tmp_path, "b", "orangutan", [_row("Bagus_V1", "Bagus", 0.1, "Eyes", "POINT", 1.0, 1.0)],
                ["Bagus_V1", "Template"])
    _, media_map = load_annotations([a, b])
    assert "Template" not in media_map


def test_duplicate_within_one_export_stays_an_issue(tmp_path):
    export = tmp_path / "x.xlsx"
    with pd.ExcelWriter(export) as writer:
        for sheet in ("S1", "S2"):
            pd.DataFrame([_row("Ana_V1", "Ana", 0.1, "Eyes", "POINT", 1.0, 1.0)], columns=COLUMNS) \
                .to_excel(writer, sheet_name=sheet, index=False)
    project = tmp_path / "x.boris"
    project.write_text(json.dumps({"observations": {"Ana_V1": {"file": {"1": ["C:/x/Ana_V1.mp4"]}}}}))
    annotations, _ = load_annotations([AnnotationSource(export=export, project=project, species="chimpanzee")])
    assert any("several sheets" in i.message for i in annotations.issues)


def test_subject_name_under_two_species_is_rejected(tmp_path, chimps):
    other = _source(tmp_path, "other", "orangutan",
                    [_row("Ana_O1", "Ana", 0.1, "Eyes", "POINT", 1.0, 1.0)], ["Ana_O1"])
    with pytest.raises(ValueError, match="'Ana'"):
        load_annotations([chimps, other])
