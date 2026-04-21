from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ImageStats:
    brightness_mean: float
    contrast: float
    saturation: float
    noise_level: float
    sharpness: float
    dynamic_range: float


class ImageStatsExtractor:
    """Extract deterministic low-level image statistics for planner context."""

    def extract(self, image: np.ndarray) -> ImageStats:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("ImageStatsExtractor expects an RGB image with shape (H, W, 3)")

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)

        brightness_mean = float(np.clip(gray.mean() / 255.0, 0.0, 1.0))
        contrast = float(np.clip(gray.std() / 64.0, 0.0, 1.0))
        saturation = float(np.clip(hsv[:, :, 1].mean() / 255.0, 0.0, 1.0))

        den = cv2.GaussianBlur(gray, (5, 5), 0)
        noise_level = float(np.clip(np.std(gray - den) / 64.0, 0.0, 1.0))

        lap = cv2.Laplacian(gray, cv2.CV_32F)
        sharpness = float(np.clip(float(lap.var()) / 800.0, 0.0, 1.0))

        p2, p98 = np.percentile(gray, [2, 98])
        dynamic_range = float(np.clip((p98 - p2) / 255.0, 0.0, 1.0))

        return ImageStats(
            brightness_mean=brightness_mean,
            contrast=contrast,
            saturation=saturation,
            noise_level=noise_level,
            sharpness=sharpness,
            dynamic_range=dynamic_range,
        )
