"""
Pipeline step 5a: predict the stored crops of some splits with a trained model.

Notebook usage:
    preds = predict_crops(run_id, ["train", "val"], species=species_by_video)

Returns one CropPrediction per usable crop: the three training classes and,
for inspection, the half-closed transition frames around blinks. Uses the
model's own TrainConfig (crop kind, input size, min_eye_confidence), so the
crops are selected and transformed exactly as in training (no augmentation).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.model.dataset import CropDataset, build_transform, input_size, load_all_records
from src.model.infer import load_model
from src.model.metrics import frame_metrics
from src.shared import (
    CLASSES,
    CROPS_DIR,
    MODEL_DIR,
    CropPrediction,
    CropRecord,
    FrameMetrics,
    SplitName,
    Species,
)


def _usable(record: CropRecord, splits: Sequence[SplitName], min_eye_confidence: float,
            include_transition: bool) -> bool:
    labels = (*CLASSES, "transition") if include_transition else CLASSES
    return (record.status == "ok" and record.split in splits and record.label in labels
            and (record.eye_confidence or 0.0) >= min_eye_confidence)


@torch.no_grad()
def predict_crops(
    run_id: str,
    splits: Sequence[SplitName],
    species: Mapping[str, Species | None] | None = None,
    include_transition: bool = True,
    model_dir: Path = MODEL_DIR,
    crops_dir: Path = CROPS_DIR,
    device: str = "mps",
    batch_size: int = 64,
) -> list[CropPrediction]:
    """Class probabilities for every usable crop of the given splits."""
    model, config = load_model(run_id, model_dir, device)
    records = [r for r in load_all_records(crops_dir)
               if _usable(r, splits, config.min_eye_confidence, include_transition)]
    dataset = CropDataset(records, config.crop_kind, build_transform(input_size(config), False), crops_dir)
    target = next(model.parameters()).device
    probs: list[list[float]] = []
    for images, _ in DataLoader(dataset, batch_size=batch_size):
        probs += torch.softmax(model(images.to(target)), dim=1).cpu().tolist()
    species = species or {}
    return [
        CropPrediction(
            video_id=r.video_id, frame=r.frame, split=r.split, label=r.label,
            species=species.get(r.video_id), crop_path=str(dataset.path(i).relative_to(crops_dir)),
            probs=tuple(round(v, 5) for v in p),
        )
        for i, (r, p) in enumerate(zip(records, probs, strict=True))
    ]


def prediction_metrics(predictions: Sequence[CropPrediction]) -> FrameMetrics:
    """Frame metrics over the predictions with a training class (transition frames ignored)."""
    scored = [p for p in predictions if p.label in CLASSES]
    return frame_metrics([CLASSES.index(p.label) for p in scored],
                         [CLASSES.index(p.predicted) for p in scored])
