from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from image_editor_ai.utils.color_management import linear_to_srgb, srgb_to_linear


def ensure_mask3(mask: Optional[np.ndarray], image_shape: tuple[int, int, int], feather_sigma: float = 5.0) -> np.ndarray:
    h, w = image_shape[:2]
    if mask is None:
        return np.ones((h, w, 3), dtype=np.float32)

    if mask.ndim == 2:
        m = np.repeat(mask[:, :, None], 3, axis=2)
    else:
        m = mask

    m = (m > 0).astype(np.float32)
    if feather_sigma > 0:
        blurred = cv2.GaussianBlur(m, (0, 0), feather_sigma)
        # Use an inner feather: clamp to original mask to prevent bleeding 
        # brightness/edits outside the subject bounds (outline glowing).
        m = np.minimum(m, blurred)
    return np.clip(m, 0.0, 1.0)


def blend_with_mask(
    base: np.ndarray,
    edited: np.ndarray,
    mask: Optional[np.ndarray],
    feather_sigma: float = 5.0,
    use_linear_space: bool = True,
    use_poisson: bool = False,
) -> np.ndarray:
    if mask is None:
        # No mask means no targeted region: return the base image unchanged.
        # Callers that want a global (full-frame) effect must pass an all-ones mask
        # or set mask=None only when they truly intend a no-op blend.
        return base

    if use_poisson:
        return poisson_blend(base, edited, mask)

    alpha = ensure_mask3(mask, base.shape, feather_sigma=feather_sigma)
    if use_linear_space:
        base_lin = srgb_to_linear(base)
        edited_lin = srgb_to_linear(edited)
        out = alpha * edited_lin + (1.0 - alpha) * base_lin
        return linear_to_srgb(out)

    out = alpha * edited.astype(np.float32) + (1.0 - alpha) * base.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def poisson_blend(base: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0 or len(ys) == 0:
        return edited
    center = (int(xs.mean()), int(ys.mean()))
    try:
        return cv2.seamlessClone(edited, base, mask_u8, center, cv2.NORMAL_CLONE)
    except Exception:
        return blend_with_mask(base, edited, mask, feather_sigma=5.0, use_linear_space=True, use_poisson=False)
