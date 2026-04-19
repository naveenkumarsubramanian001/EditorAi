from __future__ import annotations

import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.mask_utils import blend_with_mask
from image_editor_ai.utils.color_management import linear_to_srgb, srgb_to_linear


class ExposureAdjustNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        value = float(context.parameters.get("value", 0.0))
        linear = srgb_to_linear(image)
        adjusted = np.clip(linear + value * 0.22, 0.0, 1.0)
        adjusted = linear_to_srgb(adjusted)
        if target_mask is None:
            return adjusted
        return blend_with_mask(image, adjusted, target_mask)
