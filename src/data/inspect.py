"""Visual checks of the crops: contact sheets per label (for the notebooks and the report)."""

from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from src.shared import CROPS_DIR, CropKind, CropRecord

LABEL_ORDER = ("open", "closed", "transition", "not_visible")


def contact_sheet(
    records: Iterable[CropRecord],
    crops_dir: Path = CROPS_DIR,
    kind: CropKind = "eyes",
    labels: Sequence[str] = LABEL_ORDER,
    per_label: int = 8,
    tile_width: int = 240,
) -> np.ndarray:
    """RGB image: one row per label, `per_label` crops spread evenly over the data."""
    ok = sorted((r for r in records if r.status == "ok"), key=lambda r: (r.video_id, r.frame))
    tile_height = tile_width // 3 if kind == "eyes" else tile_width
    rows = []
    for label in labels:
        chosen = [r for r in ok if r.label == label]
        if len(chosen) > per_label:
            chosen = [chosen[i] for i in np.linspace(0, len(chosen) - 1, per_label).astype(int)]
        tiles = []
        for r in chosen:
            image = cv2.imread(str(Path(crops_dir) / (r.eye_path if kind == "eyes" else r.face_path)))
            image = cv2.resize(image, (tile_width, tile_height))
            caption = f"{label} {r.video_id[:14]} f{r.frame}"
            cv2.putText(image, caption, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            tiles.append(image)
        tiles += [np.zeros((tile_height, tile_width, 3), np.uint8)] * (per_label - len(tiles))
        rows.append(np.hstack(tiles))
    return cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB)
