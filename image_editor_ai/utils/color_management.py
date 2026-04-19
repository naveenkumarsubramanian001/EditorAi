from __future__ import annotations

import numpy as np


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    x = np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(image: np.ndarray) -> np.ndarray:
    x = np.clip(image, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0, 0, 255).astype(np.uint8)


def tone_map_reinhard(image: np.ndarray, white_point: float = 1.2) -> np.ndarray:
    x = np.maximum(image, 0.0)
    mapped = x / (1.0 + x)
    if white_point > 1.0:
        wp = white_point * white_point
        mapped = (mapped * (1.0 + mapped / wp)) / (1.0 + mapped)
    return np.clip(mapped, 0.0, 1.0)


def clamp_chroma_hsv(image: np.ndarray, sat_threshold: float = 0.82, reduction: float = 0.12) -> np.ndarray:
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    clip_mask = sat > sat_threshold
    if np.any(clip_mask):
        hsv[:, :, 1][clip_mask] = np.clip(hsv[:, :, 1][clip_mask] * (1.0 - reduction), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
