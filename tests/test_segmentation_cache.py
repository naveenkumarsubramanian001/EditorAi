from __future__ import annotations

import numpy as np

from image_editor_ai.segmentation.cache_manager import SegmentationCacheManager
from image_editor_ai.segmentation.sam_segmenter import CandidateMask
from image_editor_ai.segmentation.mask_tree import MaskTree, MaskNode


def test_segmentation_cache_roundtrip() -> None:
    cache = SegmentationCacheManager()
    image = np.ones((16, 16, 3), dtype=np.uint8) * 120
    candidates = [CandidateMask("root", np.ones((16, 16), dtype=np.uint8) * 255, (0, 0, 16, 16))]
    tree = MaskTree()
    tree.add_node(MaskNode(label="root", mask=candidates[0].mask, bbox=(0, 0, 16, 16), parent=None))
    cache.set(image, candidates, tree)
    payload = cache.get(image)
    assert payload is not None
    assert payload["tree"].root_label == "root"
