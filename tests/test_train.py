"""Tests for frame metrics, the crop dataset and an end-to-end mini training run."""

import csv

import cv2
import numpy as np
import pytest
import torch

from src.model.dataset import CropDataset, build_transform, select_records
from src.model.metrics import frame_metrics
from src.model.train import class_weights, train
from src.shared import CropRecord, TrainConfig

# ── metrics ───────────────────────────────────────────────────────────────────


def test_frame_metrics_confusion_and_rates():
    # classes: 0 open, 1 closed, 2 not_visible
    m = frame_metrics([0, 0, 1, 1, 2], [0, 1, 1, 1, 0])
    assert m.confusion == ((1, 1, 0), (0, 2, 0), (1, 0, 0))
    assert m.accuracy == pytest.approx(3 / 5)
    assert m.per_class["closed"].precision == pytest.approx(2 / 3)
    assert m.per_class["closed"].recall == 1.0
    assert m.per_class["not_visible"].recall == 0.0
    assert m.per_class["not_visible"].precision is None  # never predicted
    assert m.per_class["not_visible"].support == 1


def test_macro_f1_ignores_absent_classes():
    m = frame_metrics([0, 1], [0, 1])
    assert m.macro_f1 == 1.0
    assert m.per_class["not_visible"].f1 is None


def test_class_weights():
    w = class_weights([0, 0, 0, 1])
    assert w[1] > w[0] and w[2] == 0
    assert float(w[:2].mean()) == pytest.approx(1.0)


# ── synthetic crops: open = bright, closed = dark, not_visible = noise ────────


@pytest.fixture
def crops(tmp_path):
    root = tmp_path / "crops"
    rng = np.random.default_rng(0)
    records = []
    for split, n in (("train", 12), ("val", 6), ("test", 6)):
        for label, value in (("open", 200), ("closed", 40), ("not_visible", None), ("transition", 120)):
            for i in range(n):
                name = f"{split}/{label}/V_{split}_f{i:05d}.jpg"
                for kind, size in (("eyes", (96, 32)), ("faces", (64, 64))):
                    img = (rng.integers(0, 255, (size[1], size[0], 3)) if value is None
                           else np.full((size[1], size[0], 3), value)).astype(np.uint8)
                    (root / kind / name).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(root / kind / name), img)
                records.append(CropRecord(video_id=f"V_{split}", frame=i, split=split, label=label,
                                          status="ok", eye_confidence=0.9,
                                          eye_path=f"eyes/{name}", face_path=f"faces/{name}"))
    records.append(CropRecord(video_id="V_train", frame=999, split="train", label="open", status="no_face"))
    (root / "records").mkdir()
    (root / "records" / "all.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in records))
    return root, records


def test_select_records_drops_transition_failures_and_other_splits(crops):
    _, records = crops
    chosen = select_records(records, ["train"])
    assert {r.label for r in chosen} == {"open", "closed", "not_visible"}
    assert all(r.status == "ok" and r.split == "train" for r in chosen)
    assert len(chosen) == 36


def test_dataset_item_shape(crops):
    root, records = crops
    ds = CropDataset(select_records(records, ["val"]), "eyes", build_transform((32, 96), False), root)
    image, target = ds[0]
    assert image.shape == (3, 32, 96) and target in (0, 1, 2)
    assert ds.class_counts() == {"open": 6, "closed": 6, "not_visible": 6}


def test_end_to_end_training_run(crops, tmp_path):
    root, _ = crops
    config = TrainConfig(arch="resnet18", pretrained=False, epochs=2, batch_size=8,
                         img_size=(32, 96), device="cpu", notes="test")
    summary = train(config, crops_dir=root, model_dir=tmp_path / "models",
                    run_dir=tmp_path / "runs", log_path=tmp_path / "log.csv")

    assert len(summary.history) == 2 and summary.best_epoch in (1, 2)
    assert summary.n_images["train"] == {"open": 12, "closed": 12, "not_visible": 12}
    assert sum(map(sum, summary.val_metrics.confusion)) == 18
    assert (tmp_path / "models" / summary.run_id / "model.pt").exists()
    assert (tmp_path / "runs" / summary.run_id / "summary.json").exists()
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert len(rows) == 1 and rows[0]["arch"] == "resnet18" and rows[0]["notes"] == "test"


def test_run_ids_never_collide(tmp_path):
    from src.model.train import new_run_id

    config = TrainConfig()
    first = new_run_id(config, tmp_path)
    (tmp_path / first).mkdir()
    second = new_run_id(config, tmp_path)
    assert second != first and second.startswith(first.split("_")[0])


def test_frozen_vit_trains_only_the_head():
    from src.model.train import build_model
    model = build_model("vit_small_patch14_dinov2", pretrained=False, freeze_backbone=True, img_size=(42, 126))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("head.") for n in trainable)
    assert model(torch.zeros(1, 3, 42, 126)).shape == (1, 3)


def test_vit_needs_a_patch_multiple():
    from src.model.train import build_model
    with pytest.raises(ValueError, match="multiple"):
        build_model("vit_small_patch14_dinov2", pretrained=False, freeze_backbone=False, img_size=(96, 288))


def test_frozen_vit_end_to_end_and_reload(crops, tmp_path):
    from src.model import load_model
    root, _ = crops
    config = TrainConfig(arch="vit_small_patch14_dinov2", pretrained=False, freeze_backbone=True,
                         epochs=1, batch_size=8, img_size=(42, 126), device="cpu")
    summary = train(config, crops_dir=root, model_dir=tmp_path / "models",
                    run_dir=tmp_path / "runs", log_path=tmp_path / "log.csv")
    model, loaded = load_model(summary.run_id, tmp_path / "models")
    assert loaded.img_size == (42, 126) and model(torch.zeros(1, 3, 42, 126)).shape == (1, 3)
