from __future__ import annotations

import numpy as np

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec
from image_editor_ai.segmentation.mask_tree import MaskNode, MaskTree
from image_editor_ai.segmentation.subject_resolver import SubjectResolver


def test_subject_resolver_remaps_subject_target() -> None:
    tree = MaskTree()
    root = np.ones((100, 100), dtype=np.uint8) * 255
    left = np.zeros((100, 100), dtype=np.uint8)
    left[20:90, 5:35] = 255
    center = np.zeros((100, 100), dtype=np.uint8)
    center[20:90, 40:85] = 255
    tree.add_node(MaskNode(label="root", mask=root, bbox=(0, 0, 100, 100), parent=None))
    tree.add_node(MaskNode(label="subject_left", mask=left, bbox=(5, 20, 35, 90), parent="root"))
    tree.add_node(MaskNode(label="subject_center", mask=center, bbox=(40, 20, 85, 90), parent="root"))

    spec = GraphSpec(stages=[GraphStage(mode="serial", operations=[OperationSpec(node="face_brightness", target="subject", parameters={})])])
    resolver = SubjectResolver()
    resolution = resolver.resolve(tree, (100, 100, 3))
    out = resolver.remap_graph_targets(spec, resolution, prompt="edit subject")

    assert resolution.primary_subject == "subject_center"
    assert out.stages[0].operations[0].target == "subject_center"
