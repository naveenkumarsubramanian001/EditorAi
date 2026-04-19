from __future__ import annotations

from pydantic import BaseModel, Field, ConfigDict
from typing import List, Any

import numpy as np

from image_editor_ai.segmentation.mask_tree import MaskTree
from image_editor_ai.segmentation.sam_segmenter import CandidateMask, SamSegmenter


class SegmentationGuardConfig(BaseModel):
    min_subject_area_ratio: float = Field(default=0.01, description="Minimum allowable area block.")
    min_confidence: float = Field(default=0.45, description="Confidence threshold.")


class SegmentationGuardResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    candidates: List[Any] = Field(default_factory=list)
    status_codes: List[str] = Field(default_factory=list)
    fallback_actions: List[str] = Field(default_factory=list)


class SegmentationGuard:
    def __init__(self, config: SegmentationGuardConfig | None = None) -> None:
        self.config = config or SegmentationGuardConfig()
        self._alt = SamSegmenter()

    def validate(self, image: np.ndarray, candidates: list[CandidateMask], mask_tree: MaskTree | None = None) -> SegmentationGuardResult:
        status: list[str] = []
        actions: list[str] = []
        out = list(candidates)

        subject_masks = [c for c in out if "subject" in c.label_hint or "person" in c.label_hint]
        if not subject_masks:
            status.append("NO_SUBJECT_MASK")
            alt = self._alt.segment(image)
            out = alt
            actions.append("ran_alternative_segmenter")
            subject_masks = [c for c in out if "subject" in c.label_hint or "person" in c.label_hint]

        if not subject_masks:
            status.append("SUBJECT_MISSING_GRACEFUL_FALLBACK")
            actions.append("flagged_for_global_only_workflow")

        h, w = image.shape[:2]
        min_area = h * w * self.config.min_subject_area_ratio
        filtered: list[CandidateMask] = []
        for c in out:
            area = int((c.mask > 0).sum())
            if ("subject" in c.label_hint or "person" in c.label_hint) and area < min_area:
                if not any(k in c.label_hint for k in ("face", "eye", "skin", "lip", "teeth", "hair")):
                    status.append("SUBJECT_MASK_TOO_SMALL")
                    actions.append("skip_tiny_subject_mask")
                    continue
            if mask_tree is not None and c.label_hint in mask_tree.nodes:
                if mask_tree.get_confidence(c.label_hint) < self.config.min_confidence:
                    status.append("LOW_CONFIDENCE_MASK")
                    actions.append("skip_low_confidence_mask")
                    continue
            filtered.append(c)

        return SegmentationGuardResult(candidates=filtered, status_codes=status, fallback_actions=actions)
