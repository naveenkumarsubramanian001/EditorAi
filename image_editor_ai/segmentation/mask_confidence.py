from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from image_editor_ai.segmentation.sam_segmenter import CandidateMask


@dataclass
class MaskConfidenceConfig:
    threshold: float = 0.55
    min_area_ratio: float = 0.01
    max_area_ratio: float = 0.95


class MaskConfidenceScorer:
    """Computes confidence that a mask is reliable enough for targeted edits."""

    def __init__(self, config: MaskConfidenceConfig | None = None) -> None:
        self.config = config or MaskConfidenceConfig()

    def score(self, image: np.ndarray, candidate: CandidateMask, all_candidates: list[CandidateMask]) -> float:
        area_ratio = self._area_ratio(candidate.mask)
        if area_ratio <= 0.0:
            return 0.0
        area_stability = self._area_stability(area_ratio)
        boundary_smoothness = self._boundary_smoothness(candidate.mask)
        overlap_conflict = self._overlap_conflict(candidate, all_candidates)
        clip_similarity = self._clip_similarity(image, candidate.mask)
        clip_label_confidence = self._clip_label_confidence(candidate)
        score = (
            0.25 * area_stability
            + 0.2 * boundary_smoothness
            + 0.2 * clip_similarity
            + 0.2 * clip_label_confidence
            + 0.15 * (1.0 - overlap_conflict)
        )
        if any(k in candidate.label_hint for k in ("face", "eye", "skin", "lip", "teeth", "hair")):
            score += 0.35
        return float(np.clip(score, 0.0, 1.0))

    def is_confident(self, image: np.ndarray, candidate: CandidateMask, all_candidates: list[CandidateMask]) -> tuple[bool, float]:
        score = self.score(image, candidate, all_candidates)
        return score >= self.config.threshold, score

    def _area_ratio(self, mask: np.ndarray) -> float:
        return float((mask > 0).mean())

    def _area_stability(self, area_ratio: float) -> float:
        if area_ratio < self.config.min_area_ratio or area_ratio > self.config.max_area_ratio:
            return 0.0
        mid = 0.22
        return float(np.clip(1.0 - abs(area_ratio - mid) / 0.22, 0.0, 1.0))

    def _boundary_smoothness(self, mask: np.ndarray) -> float:
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        edges = cv2.Canny((mask > 0).astype(np.uint8) * 255, 50, 150)
        edge_ratio = float(edges.mean() / 255.0)
        return float(np.clip(1.0 - edge_ratio * 4.0, 0.0, 1.0))

    def _overlap_conflict(self, candidate: CandidateMask, all_candidates: list[CandidateMask]) -> float:
        cand = candidate.mask > 0
        overlaps = []
        for other in all_candidates:
            if other is candidate:
                continue
            other_mask = other.mask > 0
            denom = max(int(cand.sum()), 1)
            overlap = np.logical_and(cand, other_mask).sum() / denom
            overlaps.append(float(overlap))
        return float(np.clip(max(overlaps, default=0.0), 0.0, 1.0))

    def _clip_similarity(self, image: np.ndarray, mask: np.ndarray) -> float:
        # Heuristic fallback: regions with plausible brightness/saturation get higher confidence.
        masked = image[mask > 0]
        if masked.size == 0:
            return 0.0
        hsv = cv2.cvtColor(masked.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        sat = hsv[:, 1].astype(np.float32).mean() / 255.0
        val = hsv[:, 2].astype(np.float32).mean() / 255.0
        return float(np.clip(1.0 - abs(sat - 0.35) - abs(val - 0.55), 0.0, 1.0))

    def _clip_label_confidence(self, candidate: CandidateMask) -> float:
        val = getattr(candidate, "label_confidence", 0.5)
        try:
            return float(np.clip(float(val), 0.0, 1.0))
        except Exception:
            return 0.5
