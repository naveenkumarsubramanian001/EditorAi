from __future__ import annotations

import cv2
import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.mask_utils import blend_with_mask
from image_editor_ai.utils.color_management import linear_to_srgb, srgb_to_linear


class FaceBrightnessNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        value = float(context.parameters.get("value", 0.08))
        linear = srgb_to_linear(image)
        edited = np.clip(linear + value * 0.18, 0.0, 1.0)
        edited = linear_to_srgb(edited)
        if target_mask is None:
            return edited
        return blend_with_mask(image, edited, target_mask)


class SkinSmoothingNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        strength = float(context.parameters.get("strength", 0.12))
        smooth = cv2.bilateralFilter(image, d=7, sigmaColor=int(28 + strength * 40), sigmaSpace=int(20 + strength * 35))
        if target_mask is None:
            return smooth
        return blend_with_mask(image, smooth, target_mask)
