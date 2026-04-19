from __future__ import annotations

from image_editor_ai.planner.planner import LocalLlamaPlannerAgent, PlannerInput
from image_editor_ai.planner.vision_transcript import VisionTranscript


def test_planner_refine_plan_reduces_color_strength() -> None:
    planner = LocalLlamaPlannerAgent()
    transcript = VisionTranscript(scene="portrait", subject="person", attributes=[], background=[])
    graph = planner.plan(PlannerInput(prompt="vintage instagram brighten face", transcript=transcript))
    feedback = {"saturation_clip_pct": 10.0, "color_stability": 0.5}
    refined = planner.refine_plan(PlannerInput(prompt="vintage instagram brighten face", transcript=transcript), graph, feedback)

    original_color = None
    refined_color = None
    for stage in graph.stages:
        for op in stage.operations:
            if op.node == "color_grade":
                original_color = op.parameters.get("strength")
    for stage in refined.stages:
        for op in stage.operations:
            if op.node == "color_grade":
                refined_color = op.parameters.get("strength")
    assert refined_color is not None and original_color is not None
    assert float(refined_color) <= float(original_color)
