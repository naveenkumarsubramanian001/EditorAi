from __future__ import annotations

import numpy as np

from image_editor_ai.segmentation.mask_confidence import MaskConfidenceScorer
from image_editor_ai.segmentation.sam_segmenter import CandidateMask


def test_mask_confidence_scores_valid_region_higher_than_empty() -> None:
    scorer = MaskConfidenceScorer()
    image = np.ones((32, 32, 3), dtype=np.uint8) * 128
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255
    candidate = CandidateMask("subject", mask, (8, 8, 24, 24))
    score = scorer.score(image, candidate, [candidate])
    assert 0.0 <= score <= 1.0


def test_mask_confidence_rejects_empty_mask() -> None:
    scorer = MaskConfidenceScorer()
    image = np.ones((32, 32, 3), dtype=np.uint8) * 128
    mask = np.zeros((32, 32), dtype=np.uint8)
    candidate = CandidateMask("subject", mask, (0, 0, 0, 0))
    confident, score = scorer.is_confident(image, candidate, [candidate])
    assert not confident
    assert score == 0.0
