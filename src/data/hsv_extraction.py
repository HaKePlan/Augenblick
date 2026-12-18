"""
The course's colour-threshold object extraction, applied to our frames.

Only for the report: the grading asks to show *that and how* object
extraction fails if it is skipped. The steps mirror the lecturer's notebook
(giraffenpuzzle-objektextraktion): downscale → blank borders → HSV
threshold → erosion + dilation → connected regions → drop small regions.
OpenCV instead of scikit-image; same parameters (HsvConfig).

Notebook usage:
    result = hsv_extract(frame_bgr, HsvConfig(value_threshold=-70))
"""

import cv2
import numpy as np

from src.shared import HsvConfig, HsvRegion, HsvResult


def _threshold(channel: np.ndarray, threshold: int | None) -> np.ndarray:
    if threshold is None:
        return np.ones(channel.shape, bool)
    return channel > threshold if threshold >= 0 else channel < -threshold


def hsv_extract(image_bgr: np.ndarray, config: HsvConfig) -> HsvResult:
    """Run the extraction on one BGR frame and keep every intermediate step."""
    h, w = config.resolution
    image = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_AREA)
    rows, cols = int(h * config.fraction_rows), int(w * config.fraction_cols)
    if rows:
        image[:rows], image[h - rows:] = 0, 0
    if cols:
        image[:, :cols], image[:, w - cols:] = 0, 0

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = (_threshold(hsv[..., 0], config.hue_threshold)
            & _threshold(hsv[..., 1], config.saturation_threshold)
            & _threshold(hsv[..., 2], config.value_threshold))
    border = np.zeros((h, w), bool)        # blanked borders are never foreground
    border[rows:h - rows, cols:w - cols] = True
    mask &= border

    morphed = mask.astype(np.uint8)
    if config.erosion_size:
        morphed = cv2.erode(morphed, np.ones((config.erosion_size,) * 2, np.uint8))
    if config.dilation_size:
        morphed = cv2.dilate(morphed, np.ones((config.dilation_size,) * 2, np.uint8))

    n, _, stats, _ = cv2.connectedComponentsWithStats(morphed, connectivity=8)
    regions = [
        HsvRegion(area=int(s[cv2.CC_STAT_AREA]),
                  box=(int(s[0]), int(s[1]), int(s[0] + s[2]), int(s[1] + s[3])))
        for s in stats[1:]                      # label 0 = background
        if s[cv2.CC_STAT_AREA] >= config.min_pixels
    ]
    return HsvResult(
        image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        mask=mask,
        morphed=morphed.astype(bool),
        regions=tuple(sorted(regions, key=lambda r: r.area, reverse=True)),
    )
