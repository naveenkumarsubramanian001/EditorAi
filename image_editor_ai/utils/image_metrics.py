from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ImageMetrics:
    brightness_mean: float
    saturation_mean: float
    saturation_p95: float
    clipping_pct: float
    hue_hist_shift: float


def compute_image_metrics(image: np.ndarray, reference: np.ndarray | None = None) -> ImageMetrics:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    hue = hsv[:, :, 0].astype(np.float32)
    clipping_pct = float(((image <= 2) | (image >= 253)).mean() * 100.0)
    hue_shift = 0.0
    if reference is not None:
        ref_hsv = cv2.cvtColor(reference, cv2.COLOR_RGB2HSV)
        hue_shift = float(np.abs(hue.mean() - ref_hsv[:, :, 0].astype(np.float32).mean()))
    return ImageMetrics(
        brightness_mean=float(image.mean() / 255.0),
        saturation_mean=float(sat.mean()),
        saturation_p95=float(np.percentile(sat, 95)),
        clipping_pct=clipping_pct,
        hue_hist_shift=hue_shift,
    )
