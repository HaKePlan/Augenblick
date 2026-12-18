"""
Image-processing figures for the report (chapter "Data and image processing").

- pipeline_figure: raw frame with PrimateFace face box, eye landmarks and eye
  box → face crop → eye crops (open and closed), with the crop parameters.
- hsv_steps_figure: the course's colour-threshold extraction step by step on
  one frame (downscaled frame, threshold mask, after erosion/dilation, kept
  regions), with the PrimateFace face box for comparison.
- hsv_settings_figure: several threshold settings side by side.

All functions return matplotlib figures; 05_report_figures.ipynb saves them.
"""

from collections.abc import Mapping, Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.data.crops import cut, eye_box, face_box
from src.data.hsv_extraction import hsv_extract
from src.shared import CropConfig, Detection, HsvConfig

Box = tuple[float, float, float, float]


def _rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _box(ax: plt.Axes, box: Sequence[float], color: str, lw: float = 1.5, scale: float = 1.0) -> None:
    x1, y1, x2, y2 = (v * scale for v in box)
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, lw=lw))


def _clean(ax: plt.Axes, title: str) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


def hsv_settings_text(config: HsvConfig) -> str:
    """Short parameter string in the lecturer's notation (vth, sth, hth, es, ds, fc, fr)."""
    parts = []
    for name, value in (("hth", config.hue_threshold), ("sth", config.saturation_threshold),
                        ("vth", config.value_threshold)):
        if value is not None:
            parts.append(f"{name}={value:+d}")
    parts += [f"es={config.erosion_size}", f"ds={config.dilation_size}"]
    if config.fraction_rows or config.fraction_cols:
        parts.append(f"fr={config.fraction_rows:g}, fc={config.fraction_cols:g}")
    return ", ".join(parts)


def hsv_steps_figure(image_bgr: np.ndarray, config: HsvConfig, face: Box | None = None,
                     title: str = "") -> plt.Figure:
    """The extraction steps on one frame; green = PrimateFace face box, red = largest region."""
    result = hsv_extract(image_bgr, config)
    scale = config.resolution[1] / image_bgr.shape[1]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.4))
    axes[0].imshow(result.image)
    _clean(axes[0], f"{title}\ndownscaled, borders blanked")
    axes[1].imshow(result.mask, cmap="gray")
    _clean(axes[1], f"threshold mask\n{hsv_settings_text(config)}")
    axes[2].imshow(result.morphed, cmap="gray")
    _clean(axes[2], "after erosion + dilation")
    axes[3].imshow(result.morphed[..., None] * result.image)
    for region in result.regions:
        _box(axes[3], region.box, "tab:red", lw=1)
    if face is not None:
        _box(axes[3], face, "lime", scale=scale)
    _clean(axes[3], f"{len(result.regions)} regions ≥ {config.min_pixels} px (red)\ngreen: face found by PrimateFace")
    fig.tight_layout()
    return fig


def hsv_settings_figure(image_bgr: np.ndarray, settings: Mapping[str, HsvConfig], face: Box | None = None,
                        title: str = "") -> plt.Figure:
    """Several threshold settings on the same frame: extracted pixels, largest region in red."""
    fig, axes = plt.subplots(1, len(settings) + 1, figsize=(3.3 * (len(settings) + 1), 2.4))
    axes[0].imshow(_rgb(cv2.resize(image_bgr, (480, 270))))
    _clean(axes[0], title or "frame")
    for ax, (name, config) in zip(axes[1:], settings.items()):
        result = hsv_extract(image_bgr, config)
        scale = config.resolution[1] / image_bgr.shape[1]
        ax.imshow(result.morphed[..., None] * result.image)
        if result.regions:
            _box(ax, result.regions[0].box, "tab:red")
        if face is not None:
            _box(ax, face, "lime", scale=scale)
        _clean(ax, f"{name}: {len(result.regions)} regions\n{hsv_settings_text(config)}")
    fig.tight_layout()
    return fig


def pipeline_figure(image_bgr: np.ndarray, detection: Detection, crop_config: CropConfig,
                    closed_image_bgr: np.ndarray | None = None, closed_detection: Detection | None = None,
                    title: str = "") -> plt.Figure:
    """Raw frame with detection → face crop → eye crop (open, and closed if given)."""
    e_box = eye_box(detection.eye_points, crop_config)
    f_box = face_box(detection.box, crop_config)
    side = crop_config.face_size
    face_crop = cut(image_bgr, f_box, (side, side))
    eye_crop = cut(image_bgr, e_box, crop_config.eye_size)
    closed_crop = None
    if closed_image_bgr is not None and closed_detection is not None:
        closed_crop = cut(closed_image_bgr, eye_box(closed_detection.eye_points, crop_config), crop_config.eye_size)

    fig = plt.figure(figsize=(13, 3.2))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.9, 1, 1.5])
    ax_raw = fig.add_subplot(grid[:, 0])
    ax_raw.imshow(_rgb(image_bgr))
    _box(ax_raw, detection.box, "lime")
    _box(ax_raw, e_box, "yellow")
    points = np.array(detection.eye_points)
    ax_raw.scatter(points[:, 0], points[:, 1], s=4, c="red")
    _clean(ax_raw, f"{title} 1920×1080 frame: face box (green, score {detection.score:.2f}),\n"
                   f"12 eye landmarks (red), eye box (yellow)")
    ax_face = fig.add_subplot(grid[:, 1])
    ax_face.imshow(_rgb(face_crop))
    _clean(ax_face, f"face crop {side}×{side}\n(face_margin={crop_config.face_margin})")
    ax_open = fig.add_subplot(grid[0, 2])
    ax_open.imshow(_rgb(eye_crop))
    w, h = crop_config.eye_size
    _clean(ax_open, f"eye crop {w}×{h}, open (eye_margin={crop_config.eye_margin}, aspect {crop_config.eye_aspect:g}:1)")
    ax_closed = fig.add_subplot(grid[1, 2])
    if closed_crop is not None:
        ax_closed.imshow(_rgb(closed_crop))
        _clean(ax_closed, "eye crop, closed (annotated blink frame)")
    else:
        ax_closed.axis("off")
    fig.tight_layout()
    return fig
