from __future__ import annotations

import cv2
import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.mask_utils import blend_with_mask
from image_editor_ai.utils.color_management import linear_to_srgb, srgb_to_linear


class DenoiseNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        strength = float(context.parameters.get("strength", 0.12))
        linear = srgb_to_linear(image)
        sigma_color = 0.02 + strength * 0.08
        sigma_space = 3 + strength * 10
        denoised = cv2.bilateralFilter((linear * 255).astype(np.uint8), d=7, sigmaColor=int(sigma_color * 255), sigmaSpace=int(sigma_space))
        denoised = linear_to_srgb(denoised.astype(np.float32) / 255.0)
        if target_mask is None:
            return denoised
        return blend_with_mask(image, denoised, target_mask)
