"""Tests for linking video files to BORIS observations via the .boris project."""

import json

import pytest

from src.data import find_videos, load_media_map, match_videos


@pytest.fixture
def project(tmp_path):
    """A minimal .boris project shaped like the researchers' one."""
    data = {
        "project_name": "test",
        "observations": {
            # Windows path with forward slashes, extra date and _Cam in the name
            "Obaye_MakalaH1-9": {"file": {"1": ["C:/Users/x/Obaye_Ape/Obaye_MakalaH1-9_01.02.21_Cam.mp4"], "2": []}},
            # Windows path with backslashes
            "Lazima_TestMobali1": {"file": {"1": ["C:\\Users\\x\\Lazima_Ape\\Lazima_TestMobali1_10.11.20_Cam.mp4"]}},
            # Prefix trap: must not match Lazima_TestMobali1's file
            "Lazima_TestMobali10": {"file": {"1": ["C:/x/Lazima_TestMobali10_10.11.20_Cam.mp4"]}},
            # Observation whose video we don't have
            "Kume_MobaliH1-1": {"file": {"1": ["C:/x/Kume_MobaliH1-1_27.01.21_Cam.mp4"]}},
            # Observation without media
            "Empty": {"file": {}},
        },
    }
    path = tmp_path / "project.boris"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def video_dir(tmp_path):
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in [
        "Obaye_MakalaH1-9_01.02.21_Cam.mp4",
        "lazima_testmobali1_10.11.20_cam.MP4",   # different case
        "Lazima_TestMobali10_10.11.20_Cam.mp4",
        "Bagus_MobaliH1-7_07.12.2021_Cam.mp4",   # not in the project
        "notes.txt",                             # not a video
        ".hidden.mp4",                           # macOS metadata file
    ]:
        (folder / name).write_bytes(b"")
    return folder


def test_media_map_uses_basenames(project):
    media = load_media_map(project)
    assert media["Obaye_MakalaH1-9"] == ["Obaye_MakalaH1-9_01.02.21_Cam.mp4"]
    assert media["Lazima_TestMobali1"] == ["Lazima_TestMobali1_10.11.20_Cam.mp4"]
    assert media["Empty"] == []


def test_find_videos_skips_non_videos(video_dir):
    names = [p.name for p in find_videos(video_dir)]
    assert "notes.txt" not in names and ".hidden.mp4" not in names
    assert len(names) == 4


def test_match_videos(project, video_dir):
    report = match_videos(find_videos(video_dir), load_media_map(project))
    matched = {m.video_id: m.path.split("/")[-1] for m in report.matched}
    assert matched == {
        "Obaye_MakalaH1-9": "Obaye_MakalaH1-9_01.02.21_Cam.mp4",
        "Lazima_TestMobali1": "lazima_testmobali1_10.11.20_cam.MP4",
        "Lazima_TestMobali10": "Lazima_TestMobali10_10.11.20_Cam.mp4",
    }
    assert [p.split("/")[-1] for p in report.unmatched_files] == ["Bagus_MobaliH1-7_07.12.2021_Cam.mp4"]
    assert report.missing_files == ("Empty", "Kume_MobaliH1-1")


def test_match_videos_uses_aliases_for_renamed_files(tmp_path):
    video = tmp_path / "Obuasi_X_27.01.21_Cam(Ponima).mp4"
    media_map = {"Obuasi_X": ["Obuasi_X_27.01.21_Cam.mp4"]}
    assert match_videos([video], media_map, aliases={}).missing_files == ("Obuasi_X",)

    report = match_videos([video], media_map, aliases={video.name: "Obuasi_X_27.01.21_Cam.mp4"})
    assert [(m.video_id, m.path) for m in report.matched] == [("Obuasi_X", str(video))]
    assert report.unmatched_files == report.missing_files == ()
