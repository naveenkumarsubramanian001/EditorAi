from __future__ import annotations

import cv2
import numpy as np

from image_editor_ai.api.run_editor import build_registry
from image_editor_ai.discriminator.style_discriminator import DiscriminatorConfig, StyleDiscriminator
from image_editor_ai.enhancer.real_esrgan_enhancer import EnhancerConfig, RealESRGANEnhancer
from image_editor_ai.orchestrator.langgraph_pipeline import LangGraphImageEditorPipeline
from image_editor_ai.planner.planner import LocalLlamaPlannerAgent


def test_langgraph_stage_safety_metadata_propagation(tmp_path) -> None:
    image_path = tmp_path / "tiny_input.png"
    tiny = np.zeros((128, 128, 3), dtype=np.uint8)
    tiny[:, :] = [90, 120, 140]
    cv2.imwrite(str(image_path), cv2.cvtColor(tiny, cv2.COLOR_RGB2BGR))

    pipeline = LangGraphImageEditorPipeline.with_registry(
        registry=build_registry(),
        planner=LocalLlamaPlannerAgent(),
        enhancer=RealESRGANEnhancer(EnhancerConfig(model_name="realesrgan-stub", upscale_factor=1)),
        discriminator=StyleDiscriminator(DiscriminatorConfig(threshold=0.55)),
        max_workers=2,
    )

    state = {
        "image_path": str(image_path),
        "prompt": "brighten the main subject and keep style natural",
        "output_dir": str(tmp_path),
        "debug": False,
        "retry_count": 0,
        "max_retries": 1,
        "execution_log": [],
    }

    load_update = pipeline._load_image(state)
    state.update(load_update)
    assert "safety_state" in state
    assert "LOW_RESOLUTION_UPSCALED" in state["safety_state"].status_codes

    planner_update = pipeline._planner_agent(state)
    state.update(planner_update)
    assert "graph_spec" in state
    assert "safety_state" in state
    assert "edit_budget" in state["graph_spec"].metadata

    seg_update = pipeline._segmentation_engine(state)
    state.update(seg_update)
    assert "mask_tree" in state
    assert "safety_state" in state

    safety_meta = pipeline.pipeline_guard.to_metadata(state["safety_state"])
    assert isinstance(safety_meta.get("status_codes"), list)
    assert "LOW_RESOLUTION_UPSCALED" in safety_meta.get("status_codes", [])
    assert isinstance(safety_meta.get("mask_confidences"), dict)
