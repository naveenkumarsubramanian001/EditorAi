from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class InputValidatorConfig:
    min_resolution: int = 512
    max_resolution: int = 4096
    allowed_formats: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif")
    corruption_threshold: float = 0.01


@dataclass
class ValidationResult:
    image: np.ndarray
    accepted: bool
    tile_mode: bool
    status_codes: list[str] = field(default_factory=list)
    fallback_actions: list[str] = field(default_factory=list)


class InputValidator:
    def __init__(self, config: InputValidatorConfig | None = None) -> None:
        self.config = config or InputValidatorConfig()

    def validate(self, image: np.ndarray, image_path: str | None = None) -> ValidationResult:
        status_codes: list[str] = []
        actions: list[str] = []

        if image_path is not None:
            ext = Path(image_path).suffix.lower()
            if ext not in self.config.allowed_formats:
                status_codes.append("UNSUPPORTED_FORMAT")
                return ValidationResult(image=image, accepted=False, tile_mode=False, status_codes=status_codes, fallback_actions=actions)
            if not Path(image_path).exists():
                status_codes.append("FILE_MISSING")
                return ValidationResult(image=image, accepted=False, tile_mode=False, status_codes=status_codes, fallback_actions=actions)
            probe = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if probe is None:
                status_codes.append("FILE_INTEGRITY_FAILED")
                return ValidationResult(image=image, accepted=False, tile_mode=False, status_codes=status_codes, fallback_actions=actions)

        if image is None or image.size == 0:
            status_codes.append("EMPTY_IMAGE")
            return ValidationResult(image=np.zeros((1, 1, 3), dtype=np.uint8), accepted=False, tile_mode=False, status_codes=status_codes, fallback_actions=actions)

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            status_codes.append("GRAY_TO_RGB")
            actions.append("converted_grayscale_to_rgb")
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            status_codes.append("RGBA_TO_RGB")
            actions.append("converted_rgba_to_rgb")

        if image.ndim != 3 or image.shape[2] != 3:
            status_codes.append("INVALID_CHANNELS")
            return ValidationResult(image=image, accepted=False, tile_mode=False, status_codes=status_codes, fallback_actions=actions)

        h, w = image.shape[:2]
        if h <= 0 or w <= 0:
            status_codes.append("INVALID_DIMENSIONS")
            return ValidationResult(image=image, accepted=False, tile_mode=False, status_codes=status_codes, fallback_actions=actions)

        corrupt_mask = ~np.isfinite(image.astype(np.float32))
        corrupt_ratio = float(corrupt_mask.mean())
        if corrupt_ratio > 0.0:
            status_codes.append("CORRUPTION_DETECTED")
            image = self._repair_corruption(image)
            actions.append("inpaint_corrupt_pixels")

        if float((~np.isfinite(image.astype(np.float32))).mean()) > self.config.corruption_threshold:
            status_codes.append("CORRUPTION_UNRECOVERABLE")
            return ValidationResult(image=image, accepted=False, tile_mode=False, status_codes=status_codes, fallback_actions=actions)

        if min(h, w) < self.config.min_resolution:
            image = self._upscale_to_min(image, self.config.min_resolution)
            status_codes.append("LOW_RESOLUTION_UPSCALED")
            actions.append("applied_super_resolution_resize")

        tile_mode = max(h, w) > self.config.max_resolution
        if tile_mode:
            status_codes.append("TILE_MODE_ENABLED")
            actions.append("enabled_tile_processing")

        return ValidationResult(image=image, accepted=True, tile_mode=tile_mode, status_codes=status_codes, fallback_actions=actions)

    def _upscale_to_min(self, image: np.ndarray, min_resolution: int) -> np.ndarray:
        h, w = image.shape[:2]
        scale = max(min_resolution / max(h, 1), min_resolution / max(w, 1), 1.0)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    def _repair_corruption(self, image: np.ndarray) -> np.ndarray:
        work = image.astype(np.float32)
        bad = ~np.isfinite(work)
        if not bad.any():
            return image
        work[bad] = 0.0
        mask = bad.any(axis=2).astype(np.uint8) * 255
        repaired = cv2.inpaint(work.astype(np.uint8), mask, 3, cv2.INPAINT_TELEA)
        return repaired
