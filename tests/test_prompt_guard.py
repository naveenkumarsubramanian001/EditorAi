from __future__ import annotations

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec
from image_editor_ai.planner.prompt_guard import PromptGuard


def test_prompt_guard_resolves_brightness_conflict() -> None:
    spec = GraphSpec(stages=[GraphStage(mode="serial", operations=[OperationSpec(node="exposure_adjust", target="global", parameters={"value": 0.2})])])
    guard = PromptGuard()
    result = guard.detect_and_resolve("make it brighter but also darker", spec)

    assert "BRIGHTNESS_CONFLICT" in result.conflicts
    assert spec.stages[0].operations[0].parameters["value"] < 0
