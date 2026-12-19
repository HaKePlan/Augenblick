"""Tests for whole-video inference (tiny untrained model, fake face analyzer, synthetic video)."""

import torch

from src.model import load_model, load_scores, run_inference
from src.model.train import build_model
from src.shared import CLASSES, CropConfig, Detection, InferConfig, TrainConfig
from tests.test_extract import FakeAnalyzer, video  # noqa: F401  (fixture)

RUN = "test_run"


class CountingAnalyzer(FakeAnalyzer):
    def __init__(self):
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        return super().__call__(image)


def _save_model(model_dir):
    config = TrainConfig(arch="resnet18", pretrained=False, img_size=(32, 96), device="cpu")
    model = build_model(config.arch, pretrained=False, freeze_backbone=False)
    (model_dir / RUN).mkdir(parents=True)
    torch.save({"state_dict": model.state_dict(), "config": config.model_dump(),
                "classes": CLASSES, "epoch": 1}, model_dir / RUN / "model.pt")


def test_load_model_restores_config(tmp_path):
    _save_model(tmp_path)
    model, config = load_model(RUN, tmp_path)
    assert config.arch == "resnet18" and not model.training


def test_stride_reuses_detections_and_resume_skips(video, tmp_path):  # noqa: F811
    _save_model(tmp_path / "models")
    analyzer = CountingAnalyzer()
    infer = InferConfig(stride=5, batch_size=16, device="cpu")
    scores = run_inference({"V1": video}, RUN, CropConfig(), infer, tmp_path / "models",
                           tmp_path / "scores", analyzer)["V1"]

    assert analyzer.calls == 20                        # 100 frames, every 5th
    assert scores.n_frames == 100
    # frames 0–9 are too dark (no face at detections 0 and 5); from 10 on a face is held
    assert all(s is None for s in scores.face_score[:10])
    assert all(s is not None for s in scores.face_score[10:])
    probs = list(zip(scores.p_open[10:], scores.p_closed[10:], scores.p_not_visible[10:]))
    assert all(abs(sum(p) - 1) < 1e-3 for p in probs)
    assert scores.p_closed[0] is None
    assert scores.has_boxes and scores.eye_box[0] is None
    assert scores.face_box[10] == (10.0, 5.0, 54.0, 45.0) and scores.eye_box[10] is not None

    class Exploding:
        def __call__(self, image):
            raise AssertionError("should have been skipped")

    again = run_inference({"V1": video}, RUN, CropConfig(), infer, tmp_path / "models",
                          tmp_path / "scores", Exploding())
    assert again["V1"] == scores == load_scores(RUN, "V1", tmp_path / "scores")


def test_stride_3_holds_a_failed_detection(video, tmp_path):  # noqa: F811
    _save_model(tmp_path / "models")
    infer = InferConfig(stride=3, device="cpu")
    scores = run_inference({"V1": video}, RUN, CropConfig(), infer, tmp_path / "models",
                           tmp_path / "scores", FakeAnalyzer())["V1"]
    # detection at frame 9 fails (too dark) → no face until the next detection at 12
    assert scores.face_score[11] is None and scores.face_score[12] is not None


def test_changed_crop_settings_invalidate_the_cache(video, tmp_path):  # noqa: F811
    _save_model(tmp_path / "models")
    infer = InferConfig(stride=5, device="cpu")
    analyzer = CountingAnalyzer()
    args = (tmp_path / "models", tmp_path / "scores", analyzer)
    run_inference({"V1": video}, RUN, CropConfig(), infer, *args)
    calls = analyzer.calls
    run_inference({"V1": video}, RUN, CropConfig(), infer, *args)
    assert analyzer.calls == calls                      # same settings: reused
    new = run_inference({"V1": video}, RUN, CropConfig(eye_margin=0.3), infer, *args)["V1"]
    assert analyzer.calls == 2 * calls                  # different crops: scored again
    assert new.crop_config.eye_margin == 0.3 and new.expected_frames == 100


class CollapsedEyes(FakeAnalyzer):
    """Face found, but all eye landmarks on one point (eye box rounds to nothing)."""

    def __call__(self, image):
        return [Detection(score=0.5, box=(10, 5, 54, 45), eye_points=((30.0, 20.0),) * 12, eye_confidence=0.1)]


def test_collapsed_eye_box_means_no_face_not_a_crash(video, tmp_path):  # noqa: F811
    _save_model(tmp_path / "models")
    scores = run_inference({"V1": video}, RUN, CropConfig(), InferConfig(device="cpu"),
                           tmp_path / "models", tmp_path / "scores", CollapsedEyes())["V1"]
    assert scores.n_frames == 100 and all(s is None for s in scores.face_score)


def test_device_change_keeps_the_cache(video, tmp_path):  # noqa: F811
    _save_model(tmp_path / "models")
    analyzer = CountingAnalyzer()
    args = (tmp_path / "models", tmp_path / "scores", analyzer)
    run_inference({"V1": video}, RUN, CropConfig(device="mps"), InferConfig(device="cpu"), *args)
    calls = analyzer.calls
    run_inference({"V1": video}, RUN, CropConfig(device="cpu"), InferConfig(device="cpu"), *args)
    assert analyzer.calls == calls
