from __future__ import annotations

import cv2
import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.mask_utils import blend_with_mask
from image_editor_ai.utils.color_management import linear_to_srgb, srgb_to_linear


class BackgroundBlurNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        kernel = int(context.parameters.get("kernel", 15))
        if kernel % 2 == 0:
            kernel += 1
        linear = srgb_to_linear(image)
        blurred = cv2.GaussianBlur((linear * 255).astype(np.uint8), (kernel, kernel), sigmaX=0)
        blurred = linear_to_srgb(blurred.astype(np.float32) / 255.0)
        return blend_with_mask(image, blurred, target_mask)
