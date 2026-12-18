"""Tests for the course's colour-threshold extraction (report figure only)."""

import matplotlib
import numpy as np

from src.data import hsv_extract, hsv_steps_figure
from src.data.figures import hsv_settings_text
from src.shared import HsvConfig

matplotlib.use("Agg")


def frame():
    """960×540 BGR: dark background, one bright block, one small bright speck, bright side bars."""
    image = np.full((540, 960, 3), 20, np.uint8)
    image[100:300, 300:600] = 200         # object → 150×100 px after downscaling to 480×270
    image[400:404, 100:104] = 200         # speck → tiny region
    image[:, :60] = 230                   # side bars (like letterboxing, but bright)
    image[:, -60:] = 230
    return image


def test_value_threshold_sign_and_borders():
    bright = hsv_extract(frame(), HsvConfig(value_threshold=100, fraction_cols=0.07, min_pixels=50))
    assert len(bright.regions) == 1                       # bars blanked, speck too small
    assert bright.regions[0].box == (150, 50, 300, 150)
    dark = hsv_extract(frame(), HsvConfig(value_threshold=-100, fraction_cols=0.07, min_pixels=50))
    assert dark.mask[200, 240] and not dark.mask[100, 200]  # background kept, object not


def test_without_border_blanking_the_bars_are_regions():
    result = hsv_extract(frame(), HsvConfig(value_threshold=100, min_pixels=50))
    assert len(result.regions) == 3


def test_erosion_removes_specks():
    kept = hsv_extract(frame(), HsvConfig(value_threshold=100, fraction_cols=0.07, erosion_size=None,
                                          dilation_size=None, min_pixels=0))
    eroded = hsv_extract(frame(), HsvConfig(value_threshold=100, fraction_cols=0.07, erosion_size=5,
                                            dilation_size=5, min_pixels=0))
    assert len(kept.regions) == 2 and len(eroded.regions) == 1


def test_figure_and_parameter_text():
    assert hsv_settings_text(HsvConfig(value_threshold=-70, fraction_cols=0.13)) == "vth=-70, es=3, ds=3, fr=0, fc=0.13"
    fig = hsv_steps_figure(frame(), HsvConfig(value_threshold=100), face=(300, 100, 600, 300))
    assert len(fig.axes) == 4
