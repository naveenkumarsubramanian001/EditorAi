from __future__ import annotations

import numpy as np

from image_editor_ai.segmentation.sam_segmenter import CandidateMask
from image_editor_ai.segmentation.tree_builder import SegmentationTreeBuilder


def test_tree_builder_creates_root_and_subject_hierarchy() -> None:
    h, w = 32, 32
    root = np.ones((h, w), dtype=np.uint8) * 255

    subject = np.zeros((h, w), dtype=np.uint8)
    subject[8:26, 10:24] = 255

    face = np.zeros((h, w), dtype=np.uint8)
    face[10:16, 13:20] = 255

    background = (root - subject).clip(0, 255).astype(np.uint8)

    candidates = [
        CandidateMask("root", root, (0, 0, w, h)),
        CandidateMask("subject", subject, (10, 8, 24, 26)),
        CandidateMask("subject_face", face, (13, 10, 20, 16)),
        CandidateMask("background", background, (0, 0, w, h)),
    ]

    tree = SegmentationTreeBuilder().build(candidates)

    assert tree.root_label == "root"
    assert tree.has_label("subject")
    assert tree.has_label("background")
    assert tree.nodes["subject_face"].parent == "subject"


def test_tree_builder_does_not_inject_synthetic_subject_parts() -> None:
    h, w = 24, 24
    root = np.ones((h, w), dtype=np.uint8) * 255
    subject = np.zeros((h, w), dtype=np.uint8)
    subject[4:20, 6:18] = 255

    candidates = [
        CandidateMask("root", root, (0, 0, w, h)),
        CandidateMask("subject", subject, (6, 4, 18, 20)),
    ]

    tree = SegmentationTreeBuilder().build(candidates)
    assert tree.has_label("subject")
    assert not tree.has_label("subject_face")
    assert not tree.has_label("subject_skin")
    assert not tree.has_label("tshirt")
