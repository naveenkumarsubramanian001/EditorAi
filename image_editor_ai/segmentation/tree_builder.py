from __future__ import annotations

from typing import List

import numpy as np

from image_editor_ai.segmentation.mask_tree import MaskNode, MaskTree
from image_editor_ai.segmentation.mask_confidence import MaskConfidenceScorer
from image_editor_ai.segmentation.face_detector import FaceDetector
from image_editor_ai.segmentation.sam_segmenter import CandidateMask


class SegmentationTreeBuilder:
    def __init__(self, confidence_scorer: MaskConfidenceScorer | None = None) -> None:
        self.confidence_scorer = confidence_scorer or MaskConfidenceScorer()
        self.face_detector = FaceDetector()

    def build(self, candidates: List[CandidateMask], image: np.ndarray | None = None) -> MaskTree:
        tree = MaskTree()

        if not candidates:
            return tree

        candidates = list(candidates)
        if image is not None and not any(c.label_hint == "subject_face" for c in candidates):
            face = self.face_detector.detect_face_mask(image)
            if face is not None:
                candidates.append(face)

        root = self._get_root(candidates)
        tree.add_node(MaskNode(label="root", mask=root.mask, bbox=root.bbox, parent=None))

        non_root = [c for c in candidates if c is not root]
        used_labels: set[str] = {"root"}

        for cand in sorted(non_root, key=lambda c: int(np.sum(c.mask > 0)), reverse=True):
            base_label = cand.label_hint or "object"
            label = self._unique_label(base_label, used_labels)
            parent = self._find_parent_label(cand, tree)
            confidence = 1.0
            if image is not None:
                confident, confidence = self.confidence_scorer.is_confident(image, cand, candidates)
                if not confident:
                    continue
            tree.add_node(MaskNode(label=label, mask=cand.mask, bbox=cand.bbox, parent=parent, confidence=confidence))

        return tree

    def _get_root(self, candidates: List[CandidateMask]) -> CandidateMask:
        for c in candidates:
            if c.label_hint == "root":
                return c
        return max(candidates, key=lambda c: int(np.sum(c.mask > 0)))

    def _find_parent_label(self, child: CandidateMask, tree: MaskTree) -> str:
        child_area = max(int(np.sum(child.mask > 0)), 1)
        best_parent = "root"
        best_overlap = 0.0

        for label, node in tree.nodes.items():
            if label == "root":
                continue
            parent_mask = node.mask > 0
            overlap = np.logical_and(parent_mask, child.mask > 0).sum() / child_area
            if overlap > 0.9:
                parent_area = max(int(np.sum(parent_mask)), 1)
                size_ratio = child_area / parent_area
                if size_ratio < 0.95 and overlap > best_overlap:
                    best_parent = label
                    best_overlap = float(overlap)

        # Semantic parent override.
        if child.label_hint in {"subject_face", "subject_skin", "hair", "clothes", "tshirt"} and tree.has_label("subject"):
            return "subject"
        return best_parent

    def _unique_label(self, base: str, used: set[str]) -> str:
        if base not in used:
            used.add(base)
            return base
        idx = 1
        while f"{base}_{idx}" in used:
            idx += 1
        label = f"{base}_{idx}"
        used.add(label)
        return label
