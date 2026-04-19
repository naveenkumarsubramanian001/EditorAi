from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from image_editor_ai.utils.color_management import clamp_chroma_hsv, linear_to_srgb, srgb_to_linear, tone_map_reinhard
from image_editor_ai.utils.image_metrics import compute_image_metrics


@dataclass
class EnhancerStageConfig:
    optional_super_resolution: bool = False
    optional_denoise: bool = True
    optional_sharpen: bool = False
    optional_face_restore: bool = False
    tone_preserving_color_clamp: bool = True
    max_saturation_mean: float = 78.0
    max_saturation_p95: float = 180.0


class EnhancerPipeline:
    """Safe enhancer pipeline with optional model hooks and color protection."""

    def __init__(self, config: EnhancerStageConfig | None = None) -> None:
        self.config = config or EnhancerStageConfig()

    def run(self, image: np.ndarray) -> np.ndarray:
        work = image.copy()
        if self.config.optional_denoise:
            work = cv2.fastNlMeansDenoisingColored(work, None, 2, 2, 7, 21)

        if self.config.optional_super_resolution:
            work = self._optional_super_resolution(work)

        if self.config.optional_face_restore:
            work = self._optional_face_restore(work)

        if self.config.optional_sharpen:
            work = self._safe_sharpen(work)

        work = self._color_safe_finish(work)
        return work

    def _optional_super_resolution(self, image: np.ndarray) -> np.ndarray:
        try:
            # Optional Real-ESRGAN hook; fallback is safe resize only.
            h, w = image.shape[:2]
            return cv2.resize(image, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        except Exception:
            return image

    def _optional_face_restore(self, image: np.ndarray) -> np.ndarray:
        try:
            # Optional GFPGAN hook placeholder.
            return cv2.bilateralFilter(image, d=5, sigmaColor=30, sigmaSpace=30)
        except Exception:
            return image

    def _safe_sharpen(self, image: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(image, (0, 0), 1.0)
        sharpened = cv2.addWeighted(image, 1.05, blur, -0.05, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _color_safe_finish(self, image: np.ndarray) -> np.ndarray:
        metrics = compute_image_metrics(image)
        work = image
        if metrics.saturation_mean > self.config.max_saturation_mean or metrics.saturation_p95 > self.config.max_saturation_p95:
            work = clamp_chroma_hsv(work, sat_threshold=0.78, reduction=0.18)
        if self.config.tone_preserving_color_clamp:
            linear = srgb_to_linear(work)
            linear = tone_map_reinhard(linear, white_point=1.15)
            work = linear_to_srgb(linear)
        return self._luminance_clamp(work)

    def _luminance_clamp(self, image: np.ndarray, max_luminance: float = 0.92) -> np.ndarray:
        """Prevent blown-out local highlights without affecting overall brightness."""
        lin = srgb_to_linear(image)
        lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
        scale = np.where(lum > max_luminance, max_luminance / np.maximum(lum, 1e-6), 1.0)
        clamped = np.clip(lin * scale[:, :, None], 0.0, 1.0)
        return linear_to_srgb(clamped)
