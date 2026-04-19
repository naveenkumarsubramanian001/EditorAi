from __future__ import annotations

import numpy as np

from image_editor_ai.core.base_node import NodeContext
from image_editor_ai.nodes.diffusion import DiffusionStyleNode


def test_diffusion_node_fallback_returns_image_shape() -> None:
    image = np.ones((24, 24, 3), dtype=np.uint8) * 100
    mask = np.zeros((24, 24), dtype=np.uint8)
    mask[6:18, 6:18] = 255
    node = DiffusionStyleNode("diffusion_style_node")
    output = node.process(image=image, target_mask=mask, context=NodeContext(node_name="diffusion_style_node", target_label="subject", parameters={"prompt": "make it cinematic"}))
    assert output.shape == image.shape
