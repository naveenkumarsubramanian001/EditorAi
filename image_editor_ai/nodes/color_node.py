from __future__ import annotations

import cv2
import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.mask_utils import blend_with_mask
from image_editor_ai.utils.color_management import clamp_chroma_hsv


class VibranceNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        value = float(context.parameters.get("value", 0.08))
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + value), 0, 255)
        edited = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        edited = clamp_chroma_hsv(edited, sat_threshold=0.84, reduction=0.08)
        if target_mask is None:
            return edited
        return blend_with_mask(image, edited, target_mask)


class ColorGradeNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        style = str(context.parameters.get("style", "neutral")).lower()
        strength = float(context.parameters.get("strength", 0.08))
        contrast = float(context.parameters.get("contrast", 0.0))
        saturation = float(context.parameters.get("saturation", 0.0))
        grain = float(context.parameters.get("grain", 0.0))
        warmth = float(context.parameters.get("warmth", 0.0))
        vignette = float(context.parameters.get("vignette", 0.0))
        color_shift = context.parameters.get("color_shift", [0.0, 0.0, 0.0])

        edited = image.copy().astype(np.float32)
        edited = np.clip(edited * (1.0 + contrast), 0, 255)
        if style == "vintage":
            r_boost = strength * 2.5
            g_boost = strength * 0.6
            b_drop = strength * 1.8
            
            edited[:, :, 0] *= 1.0 + r_boost
            edited[:, :, 1] *= 1.0 + g_boost
            edited[:, :, 2] *= 1.0 - b_drop
            
            # Raised black point (fade) to emulate classic film
            fade = strength * 80.0
            edited = edited * (1.0 - fade / 255.0) + fade
        elif style == "cool":
            edited[:, :, 2] *= 1.0 + min(strength * 0.5, 0.06)

        if saturation != 0.0:
            hsv = cv2.cvtColor(np.clip(edited, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + saturation), 0, 255)
            edited = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

        if warmth != 0.0:
            edited[:, :, 0] *= 1.0 + min(warmth * 0.4, 0.08)
            edited[:, :, 2] *= 1.0 - min(warmth * 0.25, 0.05)

        if isinstance(color_shift, (list, tuple)) and len(color_shift) == 3:
            edited[:, :, 0] += float(color_shift[0]) * 255.0
            edited[:, :, 1] += float(color_shift[1]) * 255.0
            edited[:, :, 2] += float(color_shift[2]) * 255.0

        if grain > 0.0:
            # Incorporate optional tile position into the RNG seed so that
            # adjacent tiles produce coherent (not independent) grain patterns.
            # The tile processor injects "_tile_seed_offset" = row*10000 + col*1000
            # into op.parameters before calling the node.
            base_seed = int(context.parameters.get("seed", 42))
            tile_offset = int(context.parameters.get("_tile_seed_offset", 0))
            noise_seed = base_seed + tile_offset
            noise = np.random.default_rng(noise_seed).normal(
                0.0, grain * 60.0, size=edited.shape
            ).astype(np.float32)
            edited += noise

        if vignette > 0.0:
            h, w = edited.shape[:2]
            yy, xx = np.ogrid[:h, :w]
            cy, cx = h / 2.0, w / 2.0
            dist = np.sqrt(((yy - cy) / max(h, 1)) ** 2 + ((xx - cx) / max(w, 1)) ** 2)
            vign = 1.0 - np.clip(dist * (1.5 + vignette * 2.0), 0.0, 0.35)
            edited *= vign[:, :, None]

        edited = np.clip(edited, 0, 255).astype(np.uint8)
        edited = clamp_chroma_hsv(edited, sat_threshold=0.82, reduction=0.12)
        if target_mask is None:
            return edited
        return blend_with_mask(image, edited, target_mask)
