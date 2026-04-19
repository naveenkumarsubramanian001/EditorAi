from __future__ import annotations

import cv2
import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.mask_utils import blend_with_mask


class DeblurNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        sigma = float(context.parameters.get("sigma", 1.2))
        amount = float(context.parameters.get("amount", 0.75))
        blur = cv2.GaussianBlur(image, (0, 0), sigma)
        sharp = cv2.addWeighted(image, 1.0 + amount, blur, -amount, 0)
        sharp = np.clip(sharp, 0, 255).astype(np.uint8)
        return blend_with_mask(image, sharp, target_mask)
