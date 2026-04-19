from __future__ import annotations

import numpy as np
import pytest

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec
from image_editor_ai.core.pipeline import ImageEditorPipeline, PipelineConfig
from image_editor_ai.core.node_registry import NodeRegistry
from image_editor_ai.nodes.exposure_node import ExposureAdjustNode
from image_editor_ai.nodes.beauty_node import FaceBrightnessNode
from image_editor_ai.nodes.color_node import ColorGradeNode
from image_editor_ai.safety.pipeline_guard import PipelineGuardState
from image_editor_ai.segmentation.mask_tree import MaskTree, MaskNode


def test_tile_mode_mixed_nodes_no_artifacts() -> None:
    # 1. Setup minimal registry and pipeline mock
    registry = NodeRegistry()
    registry.register("exposure_adjust", ExposureAdjustNode)
    registry.register("face_brightness", FaceBrightnessNode)
    registry.register("color_grade", ColorGradeNode)

    pipeline = ImageEditorPipeline.with_registry(
        registry=registry,
        planner=None,  # type: ignore
        enhancer=None,  # type: ignore
        discriminator=None,  # type: ignore
    )
    pipeline.config = PipelineConfig(collect_intermediate=False)

    # Force tile mode parameters to trigger tiling for a small test image
    pipeline.pipeline_guard.tile_processor.config.tile_size = 64
    pipeline.pipeline_guard.tile_processor.config.overlap = 16

    # 2. Create test image: 128x128 solid gray
    image = np.ones((128, 128, 3), dtype=np.uint8) * 128

    # 3. Create a mask tree with a small face mask
    mask_tree = MaskTree()
    face_mask = np.zeros((128, 128), dtype=np.uint8)
    face_mask[40:80, 40:80] = 255
    mask_tree.add_node(MaskNode(label="root", mask=np.ones((128, 128), dtype=np.uint8) * 255, bbox=(0, 0, 128, 128)))
    mask_tree.add_node(MaskNode(label="subject_face", mask=face_mask, bbox=(40, 40, 80, 80), parent="root"))

    # 4. Create a graph spec mixing masked and global nodes
    graph_spec = GraphSpec(
        stages=[
            GraphStage(
                mode="serial",
                operations=[
                    OperationSpec(node="face_brightness", target="subject_face", parameters={"value": 0.5}),
                    OperationSpec(node="exposure_adjust", target="global", parameters={"value": 0.1}),
                ],
            ),
            GraphStage(
                mode="serial",
                operations=[
                    OperationSpec(node="color_grade", target="global", parameters={"grain": 0.1}),
                ]
            )
        ]
    )

    safety_state = PipelineGuardState(tile_mode=True)

    # 5. Execute using the tile mode logic
    execution = pipeline._execute_tile_mode(
        graph_spec=graph_spec,
        image=image,
        mask_tree=mask_tree,
        safety_state=safety_state,
    )

    result = execution.image

    # 6. Verify assertions
    # Ensure tiles were actually processed
    assert execution.metrics["tile_count"] > 0
    assert execution.metrics["masked_nodes_count"] == 1
    assert execution.metrics["global_nodes_count"] == 2

    # Check for seam artifacts: without the fix, overlapping tile edges (e.g., at x=64, y=64)
    # would accumulate extreme values (circular white spots). 
    # With the fix, we should not have random bright spots outside the face mask.
    
    # Outside the face area (e.g., top-left corner), the only effect should be the global exposure adjust
    # and some uniform grain. It should NOT be blown out to 255.
    corner_patch = result[0:20, 0:20]
    face_patch = result[50:70, 50:70]
    
    # Corner should be slightly brighter than 128, but definitely not 255
    assert np.mean(corner_patch) < 200
    
    # Seam test: check variances along the tile seam x=48 to x=80
    # Before the fix, seams had high localized variance due to feather ramp amplification
    seam_patch = result[0:20, 48:80]
    seam_std = np.std(seam_patch)
    
    # Variance should be purely from the grain (which has std approx grain*12 ~ 1.2 in float prior to uint, so very small)
    # Without the fix, the feather ramp amplification creates a noticeable brightness gradient.
    assert seam_std < 10.0  # Should be uniform, plus minor grain
