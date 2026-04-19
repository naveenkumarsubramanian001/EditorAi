from __future__ import annotations

import numpy as np

from image_editor_ai.segmentation.mask_resolver import MaskResolver
from image_editor_ai.segmentation.mask_tree import MaskNode, MaskTree


def test_mask_resolver_subtracts_higher_priority_overlap() -> None:
    tree = MaskTree()
    root = np.ones((30, 30), dtype=np.uint8) * 255
    face = np.zeros((30, 30), dtype=np.uint8)
    face[10:20, 10:20] = 255
    background = np.ones((30, 30), dtype=np.uint8) * 255

    tree.add_node(MaskNode(label="root", mask=root, bbox=(0, 0, 30, 30), parent=None))
    tree.add_node(MaskNode(label="face", mask=face.copy(), bbox=(10, 10, 20, 20), parent="root"))
    tree.add_node(MaskNode(label="background", mask=background.copy(), bbox=(0, 0, 30, 30), parent="root"))

    resolver = MaskResolver()
    resolved, meta = resolver.resolve_tree(tree)

    assert meta["conflicts_resolved"] > 0
    assert resolved.nodes["background"].mask[15, 15] == 0
