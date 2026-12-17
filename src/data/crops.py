"""
Crop geometry: eye region from the 12 eye landmarks, square face crop from
the detector box. Pure NumPy/OpenCV, no model involved.

Landmark layout (68-point scheme used by PrimateFace): indices 36–41 outline
the right eye, 42–47 the left eye. We crop one region containing both eyes:
a blink closes both, and one crop per frame keeps the dataset simple.
"""

import cv2
import numpy as np

from src.shared import CropConfig

Box = tuple[float, float, float, float]  # x1, y1, x2, y2

EYE_LANDMARKS = slice(36, 48)


def eye_box(eye_points: np.ndarray, config: CropConfig) -> Box:
    """Box around both eyes: eye span + margin on each side, fixed aspect ratio."""
    points = np.asarray(eye_points, dtype=float)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    span = max(x2 - x1, 1.0)
    width = span * (1 + 2 * config.eye_margin)
    height = width / config.eye_aspect
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def face_box(detector_box: Box, config: CropConfig) -> Box:
    """Square box around the detector box, enlarged by face_margin."""
    x1, y1, x2, y2 = detector_box
    side = max(x2 - x1, y2 - y1) * (1 + 2 * config.face_margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def cut(image: np.ndarray, box: Box, size: tuple[int, int]) -> np.ndarray:
    """Cut box out of image (black padding where it leaves the frame), resize to (w, h)."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"empty box {box}")
    pad = max(0, -x1, -y1, x2 - w, y2 - h)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    return cv2.resize(image[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA)
