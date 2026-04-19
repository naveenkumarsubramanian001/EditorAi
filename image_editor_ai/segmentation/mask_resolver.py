from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from image_editor_ai.segmentation.mask_tree import MaskTree


@dataclass
class MaskResolverConfig:
    priority: tuple[str, ...] = ("face", "skin", "hair", "clothes", "object", "background")


class MaskResolver:
    def __init__(self, config: MaskResolverConfig | None = None) -> None:
        self.config = config or MaskResolverConfig()

    def resolve_tree(self, mask_tree: MaskTree) -> tuple[MaskTree, dict[str, object]]:
        labels = list(mask_tree.nodes.keys())
        ordered = sorted(labels, key=self._priority_index)
        conflicts = 0

        for i, hi_label in enumerate(ordered):
            hi_node = mask_tree.nodes.get(hi_label)
            if hi_node is None:
                continue
            hi_mask = hi_node.mask > 0
            for lo_label in ordered[i + 1 :]:
                lo_node = mask_tree.nodes.get(lo_label)
                if lo_node is None:
                    continue
                lo_mask = lo_node.mask > 0
                overlap = np.logical_and(hi_mask, lo_mask)
                if overlap.any():
                    lo_clean = np.logical_and(lo_mask, ~hi_mask)
                    lo_node.mask = (lo_clean.astype(np.uint8) * 255).astype(np.uint8)
                    conflicts += 1

        return mask_tree, {"status_codes": ["MASK_OVERLAP_RESOLVED"], "conflicts_resolved": conflicts}

    def _priority_index(self, label: str) -> int:
        for idx, key in enumerate(self.config.priority):
            if key in label:
                return idx
        return len(self.config.priority)
