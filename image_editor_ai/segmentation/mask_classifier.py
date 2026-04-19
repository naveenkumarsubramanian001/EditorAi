from __future__ import annotations

from typing import List

import numpy as np

from image_editor_ai.segmentation.clip_labeler import ClipMaskLabeler
from image_editor_ai.segmentation.sam_segmenter import CandidateMask


class MaskClassifier:
    """CLIP-based classifier stub.

    Real version should embed crops and classify semantic labels.
    """

    def __init__(self, labeler: ClipMaskLabeler | None = None) -> None:
        self.labeler = labeler or ClipMaskLabeler()

    def classify(self, candidates: List[CandidateMask], image: np.ndarray | None = None) -> List[CandidateMask]:
        if image is None:
            return self.labeler._heuristic_classify(candidates)
        return self.labeler.classify(image=image, candidates=candidates)
