from __future__ import annotations

import numpy as np

from image_editor_ai.core.node_graph import NodeGraphExecutor
from image_editor_ai.core.node_registry import NodeRegistry
from image_editor_ai.orchestrator.langgraph_pipeline import LangGraphImageEditorPipeline, LangGraphPipelineConfig
from image_editor_ai.planner.planner import LocalLlamaPlannerAgent
from image_editor_ai.planner.vision_transcript import VisionTranscriptExtractor
from image_editor_ai.segmentation.mask_classifier import MaskClassifier
from image_editor_ai.segmentation.sam_wrapper import SamModelWrapper
from image_editor_ai.segmentation.tree_builder import SegmentationTreeBuilder


class _FakeEnhancer:
    def enhance(self, image: np.ndarray) -> np.ndarray:
        return image


class _FakeDiscriminator:
    def evaluate(self, image: np.ndarray, prompt: str):
        class _Report:
            score = 0.0
            prompt_alignment = 0.0
            artifact_score = 0.0
            style_score = 0.0
            accepted = False
            notes = ""

        _ = image
        _ = prompt
        return _Report()


def _build_pipeline(max_retries: int = 3) -> LangGraphImageEditorPipeline:
    return LangGraphImageEditorPipeline(
        planner=LocalLlamaPlannerAgent(),
        segmenter=SamModelWrapper(),
        classifier=MaskClassifier(),
        tree_builder=SegmentationTreeBuilder(),
        executor=NodeGraphExecutor(registry=NodeRegistry()),
        enhancer=_FakeEnhancer(),
        discriminator=_FakeDiscriminator(),
        transcript_extractor=VisionTranscriptExtractor(),
        config=LangGraphPipelineConfig(max_retries=max_retries),
    )


def test_retry_router_outputs_when_accepted() -> None:
    pipeline = _build_pipeline(max_retries=3)
    state = {"accepted": True, "retry_count": 0, "max_retries": 3}
    assert pipeline._routing_after_discriminator(state) == "output"


def test_retry_router_retries_before_limit() -> None:
    pipeline = _build_pipeline(max_retries=3)
    state = {"accepted": False, "retry_count": 0, "max_retries": 3}
    decision = pipeline._routing_after_discriminator(state)
    assert decision == "retry"
    assert state["retry_count"] == 1


def test_retry_router_outputs_at_limit() -> None:
    pipeline = _build_pipeline(max_retries=3)
    state = {"accepted": False, "retry_count": 2, "max_retries": 3}
    assert pipeline._routing_after_discriminator(state) == "output"
