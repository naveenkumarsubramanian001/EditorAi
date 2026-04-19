from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from image_editor_ai.segmentation.mask_tree import MaskTree
from image_editor_ai.utils.image_utils import save_image


class SegmentationReportBuilder:
    def save(self, image: np.ndarray, mask_tree: MaskTree, output_dir: str) -> dict[str, str]:
        os.makedirs(output_dir, exist_ok=True)

        overlay = image.copy()
        stats: list[dict[str, Any]] = []
        for label, node in mask_tree.nodes.items():
            if label == "root":
                continue
            color = self._color(label)
            mask = node.mask > 0
            overlay[mask] = (0.6 * overlay[mask] + 0.4 * color).astype(np.uint8)
            stats.append(
                {
                    "label": label,
                    "area": int(mask.sum()),
                    "confidence": float(node.confidence),
                    "bbox": list(node.bbox),
                }
            )

        overlay_path = os.path.join(output_dir, "segmentation_overlay.png")
        tree_path = os.path.join(output_dir, "mask_tree.json")
        stats_path = os.path.join(output_dir, "mask_stats.json")

        save_image(overlay, overlay_path)
        with open(tree_path, "w", encoding="utf-8") as f:
            json.dump(mask_tree.to_dict(), f, indent=2)

        payload = {
            "mask_count": len(stats),
            "masks": stats,
        }
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return {
            "overlay": overlay_path,
            "tree": tree_path,
            "stats": stats_path,
        }

    def _color(self, label: str) -> np.ndarray:
        val = abs(hash(label)) % 255
        return np.array([val, (val * 2) % 255, (val * 3) % 255], dtype=np.uint8)
