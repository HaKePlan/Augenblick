"""Tests for crop geometry and the extraction runner (fake analyzer, synthetic video)."""

import cv2
import numpy as np
import pytest

from src.data.crops import cut, eye_box, face_box
from src.data.extract import is_done, load_records, process_video, read_frames, write_manifest
from src.shared import CropConfig, Detection, FrameManifest, FrameSample

CFG = CropConfig()


# ── geometry ──────────────────────────────────────────────────────────────────


def test_eye_box_has_margin_and_aspect():
    points = np.array([[100, 50], [200, 50], [150, 40], [150, 60]] * 3)
    x1, y1, x2, y2 = eye_box(points, CFG)
    assert (x2 - x1) == pytest.approx(100 * 1.5)  # span 100 + 25 % each side
    assert (x2 - x1) / (y2 - y1) == pytest.approx(3.0)
    assert (x1 + x2) / 2 == pytest.approx(150) and (y1 + y2) / 2 == pytest.approx(50)


def test_face_box_is_square_and_centred():
    x1, y1, x2, y2 = face_box((100, 100, 300, 200), CFG)
    assert x2 - x1 == pytest.approx(y2 - y1) == pytest.approx(240)
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == pytest.approx((200, 150))


def test_cut_pads_outside_the_frame():
    image = np.full((100, 100, 3), 255, np.uint8)
    crop = cut(image, (-50, -50, 50, 50), (100, 100))
    assert crop.shape == (100, 100, 3)
    assert crop[10, 10].sum() == 0          # padding is black
    assert crop[90, 90].sum() == 3 * 255    # inside the image


# ── synthetic video: frame i has gray level 2*i ───────────────────────────────


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(100):
        writer.write(np.full((48, 64, 3), 2 * i, np.uint8))
    writer.release()
    return path


def frame_index(image):
    return round(float(image.mean()) / 2)


def test_read_frames_returns_exactly_the_wanted_frames(video):
    got = {i: frame_index(img) for i, img in read_frames(video, [70, 3, 4, 50, 99])}
    assert got == {3: 3, 4: 4, 50: 50, 70: 70, 99: 99}


def test_read_frames_beyond_the_end_gives_none(video):
    assert dict(read_frames(video, [150]))[150] is None


# ── runner with a fake analyzer ───────────────────────────────────────────────


def sample(frame, label="open"):
    return FrameSample(video_id="V1", subject="A", split="train", frame=frame,
                       time_s=frame / 25, label=label)


class FakeAnalyzer:
    """Finds a face in every frame except those darker than gray level 20 (frames < 10)."""

    def __call__(self, image):
        if image.mean() < 20:
            return []
        eyes = tuple((float(x), 20.0) for x in np.linspace(20, 44, 12))
        return [Detection(score=0.9, box=(10, 5, 54, 45), eye_points=eyes, eye_confidence=0.95)]


def test_process_video_writes_crops_records_and_checkpoint(video, tmp_path):
    crops = tmp_path / "crops"
    samples = [sample(5, "not_visible"), sample(30, "closed"), sample(60), sample(200)]
    records = process_video(video, samples, FakeAnalyzer(), crops, CFG)

    status = {r.frame: r.status for r in records}
    assert status == {5: "no_face", 30: "ok", 60: "ok", 200: "read_error"}
    ok = next(r for r in records if r.frame == 30)
    assert ok.eye_path == "eyes/train/closed/V1_f00030.jpg"
    eye = cv2.imread(str(crops / ok.eye_path))
    assert eye.shape == (128, 384, 3)
    assert frame_index(eye) == 30          # crop really comes from frame 30
    assert (crops / ok.face_path).exists()

    assert load_records(crops, "V1") == records
    assert is_done(crops, samples)
    assert not is_done(crops, samples + [sample(70)])  # new sample → not done


def test_manifest_protection(tmp_path):
    path = tmp_path / "manifest.json"
    first = FrameManifest(config={}, samples=(sample(1),))
    assert write_manifest(first, path) == "written"
    assert write_manifest(first, path) == "unchanged"
    grown = FrameManifest(config={}, samples=(sample(1), sample(2)))
    assert write_manifest(grown, path) == "written"          # only additions: fine
    changed = FrameManifest(config={}, samples=(sample(1, "closed"),))
    with pytest.raises(RuntimeError):
        write_manifest(changed, path)
    assert write_manifest(changed, path, force=True) == "written"


# ── whole step ────────────────────────────────────────────────────────────────


def test_run_extraction_end_to_end_and_resume(video, tmp_path):
    from src.data import crop_summary, run_extraction
    from src.shared import BorisAnnotations, EyeEvent, SplitAssignment, SplitTable, VideoInfo

    annotations = BorisAnnotations(
        source="test",
        videos=(VideoInfo(video_id="V1", subject="A", sheet="s", media_duration_s=4.0, fps=25.0),),
        events=(EyeEvent(video_id="V1", subject="A", event_type="blink", start_s=2.0, stop_s=2.0),),
        issues=(),
    )
    table = SplitTable(salt="x", val_fraction=0.15, test_fraction=0.15,
                       assignments=(SplitAssignment(video_id="V1", subject="A", session="A_d", split="train"),))
    kwargs = dict(crops_dir=tmp_path / "crops", manifest_path=tmp_path / "manifest.json", analyzer=FakeAnalyzer())

    records = run_extraction(annotations, {"V1": video}, table, **kwargs)
    labels = {r.label for r in records}
    assert {"closed", "transition", "open"} <= labels
    assert all(r.split == "train" for r in records)
    assert "closed 3/0/0" in crop_summary(records)

    class Exploding:
        def __call__(self, image):
            raise AssertionError("must not run: video is already done")

    again = run_extraction(annotations, {"V1": video}, table, **{**kwargs, "analyzer": Exploding()})
    assert again == records


def test_collapsed_eye_box_gives_no_face_record(video, tmp_path):
    class Collapsed:
        def __call__(self, image):
            return [Detection(score=0.5, box=(10, 5, 54, 45), eye_points=((30.0, 20.0),) * 12,
                              eye_confidence=0.1)]

    records = process_video(video, [sample(30, "closed")], Collapsed(), tmp_path / "crops", CFG)
    assert [r.status for r in records] == ["no_face"]
