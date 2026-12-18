"""
Image dataset of eye (or face) crops for training and evaluation.

Reads the per-video crop records written by src/data/extract.py, keeps
successful crops of the three training classes, and serves
(image tensor, class id) pairs. Transition frames are never part of it.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.shared import CLASSES, CROPS_DIR, CropKind, CropRecord, SplitName, TrainConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_all_records(crops_dir: Path = CROPS_DIR) -> list[CropRecord]:
    records: list[CropRecord] = []
    for path in sorted((crops_dir / "records").glob("*.jsonl")):
        records += [CropRecord.model_validate_json(line) for line in path.read_text().splitlines() if line]
    return records


def select_records(
    records: Iterable[CropRecord],
    splits: Sequence[SplitName],
    min_eye_confidence: float = 0.0,
) -> list[CropRecord]:
    """Usable crops of the training classes in the given splits."""
    return [
        r for r in records
        if r.status == "ok"
        and r.split in splits
        and r.label in CLASSES
        and (r.eye_confidence or 0.0) >= min_eye_confidence
    ]


def input_size(config: TrainConfig) -> tuple[int, int]:
    """(h, w) the network sees: img_size for eye crops, square (h, h) for face crops."""
    return config.img_size if config.crop_kind == "eyes" else (config.img_size[0],) * 2


def build_transform(img_size: tuple[int, int], train: bool) -> T.Compose:
    """Resize + (for training) augmentation + ImageNet normalisation."""
    steps: list = [T.ToImage(), T.Resize(img_size, antialias=True)]
    if train:
        steps += [
            T.RandomHorizontalFlip(),  # left/right eye are symmetric enough
            T.RandomAffine(degrees=8, translate=(0.05, 0.08), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2),  # dark videos
        ]
    steps += [T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)


class CropDataset(Dataset):
    def __init__(
        self,
        records: Sequence[CropRecord],
        crop_kind: CropKind,
        transform: T.Compose,
        crops_dir: Path = CROPS_DIR,
    ) -> None:
        self.records = list(records)
        self.crop_kind = crop_kind
        self.transform = transform
        self.crops_dir = Path(crops_dir)
        # transition frames have no training class: target -1 (only used for prediction)
        self.targets = [CLASSES.index(r.label) if r.label in CLASSES else -1 for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def path(self, index: int) -> Path:
        record = self.records[index]
        rel = record.eye_path if self.crop_kind == "eyes" else record.face_path
        return self.crops_dir / rel

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = cv2.imread(str(self.path(index)))
        if image is None:
            raise FileNotFoundError(self.path(index))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.transform(image), self.targets[index]

    def class_counts(self) -> dict[str, int]:
        counts = Counter(self.targets)
        return {name: counts.get(i, 0) for i, name in enumerate(CLASSES)}
