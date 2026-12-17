"""Tests for the session-level split."""

from datetime import date

import pytest

from src.data.split import (
    assign_splits,
    hash_unit,
    load_split,
    recording_date,
    split_sessions,
    write_split,
)
from src.shared import SplitConfig, VideoInfo


def video(video_id, subject="Obaye"):
    return VideoInfo(video_id=video_id, subject=subject, sheet="s")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Obaye_MakalaH1-9_01.02.21_Cam.mp4", date(2021, 2, 1)),
        ("Bagus_MobaliH1-10_07.12.2021_Cam.mp4", date(2021, 12, 7)),
        ("MajaNew_TestMobali3.3_28.11.2022_Cam.mp4", date(2022, 11, 28)),  # "3.3" is not a date
        ("Kume_TestMobali2_6.1.21_Cam.mp4", date(2021, 1, 6)),
        ("no_date_here.mp4", None),
        ("X_31.02.21_Cam.mp4", None),  # invalid date
    ],
)
def test_recording_date(name, expected):
    assert recording_date(name) == expected


def test_clips_of_one_session_share_a_split():
    media = {f"Obaye_C{i}": [f"Obaye_C{i}_01.02.21_Cam.mp4"] for i in range(10)}
    table = assign_splits([video(v) for v in media], media)
    assert {a.session for a in table.assignments} == {"Obaye_2021-02-01"}
    assert len({a.split for a in table.assignments}) == 1


def test_same_date_different_animal_is_a_different_session():
    media = {"A_1": ["A_1_01.02.21_Cam.mp4"], "B_1": ["B_1_01.02.21_Cam.mp4"]}
    table = assign_splits([video("A_1", "A"), video("B_1", "B")], media)
    assert {a.session for a in table.assignments} == {"A_2021-02-01", "B_2021-02-01"}


def test_undated_observation_gets_own_session():
    table = assign_splits([video("X_1")], {"X_1": ["X_1_Cam.mp4"]})
    assert table.assignments[0].session == "X_1"
    assert table.undated == ("X_1",)


def test_blink_shares_are_balanced_per_subject():
    # 40 sessions with uneven weights: shares should land near the targets.
    weights = {f"S_{i}": float(1 + i % 7) for i in range(40)}
    result = split_sessions(weights, SplitConfig(val_fraction=0.15, test_fraction=0.15))
    total = sum(weights.values())
    share = {s: sum(w for k, w in weights.items() if result[k] == s) / total for s in ("test", "val")}
    assert share["test"] == pytest.approx(0.15, abs=0.04)
    assert share["val"] == pytest.approx(0.15, abs=0.04)


def test_every_split_gets_a_session_from_three_sessions_on():
    result = split_sessions({"a": 50.0, "b": 1.0, "c": 1.0}, SplitConfig())
    assert set(result.values()) == {"train", "val", "test"}


def test_two_sessions_never_leave_nothing_for_training():
    result = split_sessions({"a": 1.0, "b": 1.0}, SplitConfig())
    assert "train" in result.values()


def test_balances_blinks_across_animals():
    media, videos, blinks = {}, [], {}
    for subject in ("A", "B", "C"):
        for day in range(1, 11):
            vid = f"{subject}_{day}"
            media[vid] = [f"{vid}_{day:02d}.01.21_Cam.mp4"]
            videos.append(video(vid, subject))
            blinks[vid] = day  # uneven blink counts
    table = assign_splits(videos, media, blinks)
    for subject in ("A", "B", "C"):
        splits = {a.split for a in table.assignments if a.subject == subject}
        assert splits == {"train", "val", "test"}


def test_hash_is_deterministic_and_salted():
    assert hash_unit("Obaye_2021-02-01", "a") == hash_unit("Obaye_2021-02-01", "a")
    assert hash_unit("Obaye_2021-02-01", "a") != hash_unit("Obaye_2021-02-01", "b")
    assert 0 <= hash_unit("x", "a") < 1


def test_adding_a_new_animal_never_moves_existing_ones():
    media = {f"A_{i}": [f"A_{i}_{1 + i:02d}.01.21_Cam.mp4"] for i in range(10)}
    before = assign_splits([video(v, "A") for v in media], media)
    media.update({f"B_{i}": [f"B_{i}_{1 + i:02d}.01.21_Cam.mp4"] for i in range(10)})
    after = assign_splits([video(v, v[0]) for v in media], media)
    after_by_id = {a.video_id: a.split for a in after.assignments}
    assert all(after_by_id[a.video_id] == a.split for a in before.assignments)


def test_is_deterministic():
    media = {f"V{i}": [f"V{i}_{1 + i:02d}.01.21_Cam.mp4"] for i in range(15)}
    assert assign_splits([video(v) for v in media], media) == assign_splits([video(v) for v in media], media)


def test_config_rejects_no_training_data():
    with pytest.raises(ValueError):
        SplitConfig(val_fraction=0.5, test_fraction=0.5)


# ── overwrite protection ──────────────────────────────────────────────────────


def _table(n, salt="blink-split-v1"):
    # one animal per video, so adding videos only adds new animals
    media = {f"V{i}": [f"V{i}_{1 + i:02d}.01.21_Cam.mp4"] for i in range(n)}
    return assign_splits([video(v, v) for v in media], media, config=SplitConfig(salt=salt))


def test_write_created_unchanged_extended(tmp_path):
    path = tmp_path / "splits.json"
    assert write_split(_table(5), path) == "created"
    assert write_split(_table(5), path) == "unchanged"
    assert write_split(_table(8), path) == "extended"
    assert load_split(path) == _table(8)


def test_write_refuses_to_move_existing_assignments(tmp_path):
    path = tmp_path / "splits.json"
    write_split(_table(20), path)
    with pytest.raises(RuntimeError, match="would change"):
        write_split(_table(20, salt="other"), path)
    assert write_split(_table(20, salt="other"), path, force=True) == "overwritten"


def test_write_refuses_to_drop_observations(tmp_path):
    path = tmp_path / "splits.json"
    write_split(_table(5), path)
    with pytest.raises(RuntimeError):
        write_split(_table(3), path)
