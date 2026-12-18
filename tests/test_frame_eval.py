"""Tests for frame-level evaluation of crop predictions."""

import pytest

from src.evaluation import (calibration, metrics_by_species, metrics_table, most_confident_errors,
                            offset_profile, wilson_interval)
from src.model import predict_crops, prediction_metrics
from src.shared import BorisAnnotations, CropPrediction, EyeEvent, LabelConfig, VideoInfo
from tests.test_infer import RUN, _save_model
from tests.test_train import crops  # noqa: F401  (fixture)


def pred(label, probs, frame=0, video="V", species="chimpanzee"):
    return CropPrediction(video_id=video, frame=frame, split="val", label=label, species=species,
                          crop_path="x.jpg", probs=probs)


def test_wilson_interval():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson_interval(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_metrics_ignore_transition_and_split_by_species():
    preds = [pred("open", (0.8, 0.1, 0.1)), pred("closed", (0.2, 0.7, 0.1)),
             pred("closed", (0.6, 0.3, 0.1), species="orangutan"), pred("transition", (0.1, 0.8, 0.1))]
    m = prediction_metrics(preds)
    assert sum(map(sum, m.confusion)) == 3
    by = metrics_by_species(preds)
    assert by["chimpanzee"].accuracy == 1.0 and by["orangutan"].accuracy == 0.0
    assert "macro-F1" in metrics_table(m)


def test_most_confident_errors_sorted():
    preds = [pred("closed", (0.6, 0.3, 0.1)), pred("closed", (0.9, 0.05, 0.05)),
             pred("open", (0.9, 0.05, 0.05)), pred("transition", (0.99, 0.0, 0.01))]
    errors = most_confident_errors(preds)
    assert [e.confidence for e in errors] == [0.9, 0.6]


def test_calibration_bins():
    preds = [pred("open", (0.95, 0.03, 0.02)), pred("closed", (0.92, 0.04, 0.04)), pred("open", (0.55, 0.4, 0.05))]
    bins = calibration(preds, n_bins=10)
    top, mid = bins[9], bins[5]
    assert (top.n, top.accuracy) == (2, 0.5) and (mid.n, mid.accuracy) == (1, 1.0)
    assert sum(b.n for b in bins) == 3 and bins[0].accuracy is None


def test_offset_profile():
    ann = BorisAnnotations(
        source="x",
        events=(EyeEvent(video_id="V", subject="A", event_type="blink", start_s=1.0, stop_s=1.0),),  # frame 25
        videos=(VideoInfo(video_id="V", subject="A", sheet="s", fps=25.0),),
        issues=(),
    )
    preds = [pred("closed", (0.1, 0.9, 0.0), frame=25), pred("closed", (0.3, 0.7, 0.0), frame=26),
             pred("transition", (0.8, 0.2, 0.0), frame=27), pred("transition", (0.6, 0.4, 0.0), frame=23),
             pred("open", (0.9, 0.1, 0.0), frame=26), pred("closed", (0.1, 0.9, 0.0), frame=30)]
    rows = {r.offset: r for r in offset_profile(preds, ann)}
    assert set(rows) == {-2, 0, 1, 2}
    assert rows[0].mean_p_closed == pytest.approx(0.9) and rows[2].share_predicted_closed == 0.0


def test_predict_crops_end_to_end(crops, tmp_path):  # noqa: F811
    root, _ = crops
    _save_model(tmp_path / "models")
    preds = predict_crops(RUN, ["val"], species={"V_val": "orangutan"},
                          model_dir=tmp_path / "models", crops_dir=root, device="cpu")
    assert len(preds) == 24                                # 6 each of open/closed/not_visible/transition
    assert {p.species for p in preds} == {"orangutan"}
    assert all(abs(sum(p.probs) - 1) < 1e-3 for p in preds)
    assert (root / preds[0].crop_path).exists()
    no_transition = predict_crops(RUN, ["val"], include_transition=False,
                                  model_dir=tmp_path / "models", crops_dir=root, device="cpu")
    assert len(no_transition) == 18


def test_offset_profile_uses_expected_fps_when_export_has_none():
    ann = BorisAnnotations(
        source="x",
        events=(EyeEvent(video_id="V", subject="A", event_type="blink", start_s=1.0, stop_s=1.0),),
        videos=(VideoInfo(video_id="V", subject="A", sheet="s", fps=None),),
        issues=(),
    )
    preds = [pred("closed", (0.1, 0.9, 0.0), frame=30)]   # frame 30 = 1.0 s at 30 fps
    rows = offset_profile(preds, ann, LabelConfig(expected_fps=30.0))
    assert [r.offset for r in rows] == [0]
