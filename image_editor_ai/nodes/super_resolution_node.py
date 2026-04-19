from __future__ import annotations

import cv2
import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.mask_utils import blend_with_mask


class SuperResolutionNode(BaseNode):
    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        scale = float(context.parameters.get("scale", 1.25))
        h, w = image.shape[:2]
        up_w = max(int(round(w * scale)), w)
        up_h = max(int(round(h * scale)), h)
        up = cv2.resize(image, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        restored = cv2.resize(up, (w, h), interpolation=cv2.INTER_AREA)
        return blend_with_mask(image, restored, target_mask)
