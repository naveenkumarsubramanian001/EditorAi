from __future__ import annotations

from image_editor_ai.perception.context_builder import StructuredImageContext
from image_editor_ai.perception.image_stats import ImageStats
from image_editor_ai.planner.planner import EditingStrategy, LocalLlamaPlannerAgent, PlannerInput
from image_editor_ai.planner.vision_transcript import VisionTranscript


class _PlannerStub(LocalLlamaPlannerAgent):
    def __init__(self) -> None:
        super().__init__(model_name="stub", use_ollama=False)

    def _try_llama_cpp_analysis_json(self, planner_input: PlannerInput):
        _ = planner_input
        return EditingStrategy(
            primary_subject="subject_face",
            image_quality_assessment="good",
            recommended_edits=["face_brightness", "background_blur"],
            risk_factors=["saturation_clipping"],
        )

    def _try_llama_cpp_plan_json(self, planner_input: PlannerInput, strategy: EditingStrategy):
        _ = planner_input
        _ = strategy
        return {
            "context_of_image": "portrait",
            "global_edits": [],
            "segment_edits": [
                {
                    "segment_name": "background",
                    "edit_type": "color_scale",
                    "nodes": [{"node_type": "color_grade", "target": "background", "params": {"style": "neutral"}}],
                },
                {
                    "segment_name": "subject_face",
                    "edit_type": "color_scale",
                    "nodes": [{"node_type": "face_brightness", "target": "subject_face", "params": {"value": 0.1}}],
                },
            ],
            "final_touchups": [],
        }


def test_planner_stores_semantic_plan_and_strategy_metadata() -> None:
    planner = _PlannerStub()
    transcript = VisionTranscript(scene="portrait", subject="person", attributes=["soft light"], background=["street"])
    stats = ImageStats(
        brightness_mean=0.55,
        contrast=0.42,
        saturation=0.33,
        noise_level=0.12,
        sharpness=0.64,
        dynamic_range=0.58,
    )
    structured_context = StructuredImageContext(
        scene_summary=transcript.summary_text(),
        lighting="balanced",
        noise_level="low",
        background_complexity="moderate",
        subject_count=1,
        dominant_objects=["person", "street"],
        image_stats=stats,
        available_labels=["root", "subject_face", "background"],
    )

    graph = planner.plan(
        PlannerInput(
            prompt="brighten face and keep background subtle",
            transcript=transcript,
            structured_context=structured_context,
            image_stats=stats,
            available_labels=["root", "subject_face", "background"],
        )
    )

    assert "semantic_plan" in graph.metadata
    assert "editing_strategy" in graph.metadata
    # Priority should place face edits before background edits.
    assert graph.stages[0].operations[0].target == "subject_face"
