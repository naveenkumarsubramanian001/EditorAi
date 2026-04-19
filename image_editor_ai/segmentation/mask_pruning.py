from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from image_editor_ai.segmentation.sam_segmenter import CandidateMask


@dataclass
class MaskPruningConfig:
    min_area_ratio: float = 0.005
    top_k_objects: int = 12


class MaskPruner:
    def __init__(self, config: MaskPruningConfig | None = None) -> None:
        self.config = config or MaskPruningConfig()

    def prune(self, candidates: list[CandidateMask], image_shape: tuple[int, int, int]) -> tuple[list[CandidateMask], dict[str, object]]:
        h, w = image_shape[:2]
        total_area = float(max(h * w, 1))

        kept: list[tuple[CandidateMask, float]] = []
        dropped: list[str] = []

        for c in candidates:
            area = float((c.mask > 0).sum())
            area_ratio = area / total_area
            if c.label_hint != "root" and area_ratio < self.config.min_area_ratio:
                if not any(k in c.label_hint for k in ("face", "eye", "skin", "lip", "teeth", "hair")):
                    dropped.append(c.label_hint)
                    continue

            score = self._importance_score(c, image_shape, area_ratio)
            kept.append((c, score))

        root = [item for item in kept if item[0].label_hint == "root"]
        non_root = [item for item in kept if item[0].label_hint != "root"]
        non_root.sort(key=lambda x: x[1], reverse=True)
        non_root = non_root[: self.config.top_k_objects]

        pruned = [item[0] for item in root + non_root]
        meta = {
            "status_codes": ["MASKS_PRUNED"] if dropped else ["MASKS_UNCHANGED"],
            "dropped_labels": dropped,
            "kept_labels": [c.label_hint for c in pruned],
        }
        return pruned, meta

    def _importance_score(self, candidate: CandidateMask, image_shape: tuple[int, int, int], area_ratio: float) -> float:
        h, w = image_shape[:2]
        x0, y0, x1, y1 = candidate.bbox
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        center_dist = ((cx - w * 0.5) ** 2 + (cy - h * 0.5) ** 2) ** 0.5
        center_score = 1.0 - min(center_dist / max((w**2 + h**2) ** 0.5, 1.0), 1.0)

        semantic = 0.3
        label = candidate.label_hint
        if any(k in label for k in ("face", "skin", "hair")):
            semantic = 1.0
        elif any(k in label for k in ("subject", "person", "clothes")):
            semantic = 0.8
        elif any(k in label for k in ("background", "sky", "scenery")):
            semantic = 0.6

        return float(0.5 * area_ratio + 0.25 * center_score + 0.25 * semantic)
