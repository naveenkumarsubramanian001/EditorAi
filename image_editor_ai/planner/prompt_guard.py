from __future__ import annotations

from pydantic import BaseModel, Field
from typing import List

from image_editor_ai.core.types import GraphSpec


class PromptGuardResult(BaseModel):
    conflicts: List[str] = Field(default_factory=list, description="Identified conflicting edit constraints.")
    actions: List[str] = Field(default_factory=list, description="Dynamic alterations applied to resolve constraints.")


class PromptGuard:
    def detect_and_resolve(self, prompt: str, graph_spec: GraphSpec) -> PromptGuardResult:
        prompt_l = prompt.lower()
        result = PromptGuardResult()

        bright_up = sum(1 for k in ("brighten", "brighter", "increase brightness", "lighter") if k in prompt_l)
        bright_down = sum(1 for k in ("darker", "decrease brightness", "darken") if k in prompt_l)
        
        contrast_up = sum(1 for k in ("increase contrast", "high contrast", "punchy") if k in prompt_l)
        contrast_down = sum(1 for k in ("soften contrast", "decrease contrast", "low contrast", "fade") if k in prompt_l)

        if bright_up > 0 and bright_down > 0:
            result.conflicts.append("BRIGHTNESS_CONFLICT")
            # Intelligent compromise: instead of overriding, compute weighted average
            total = bright_up + bright_down
            weighted_factor = (bright_up - bright_down) / total  # -1.0 to 1.0
            
            for stage in graph_spec.stages:
                for op in stage.operations:
                    if op.node == "exposure_adjust":
                        current_val = float(op.parameters.get("value", 0.0))
                        # Scale the desired edit by the weighted conflict factor, capping magnitude
                        adjusted_val = abs(current_val) * weighted_factor * 0.5 
                        op.parameters["value"] = round(adjusted_val, 3)
            result.actions.append(f"resolved_brightness_conflict_with_weight_{round(weighted_factor,2)}")

        if contrast_up > 0 and contrast_down > 0:
            result.conflicts.append("CONTRAST_CONFLICT")
            total = contrast_up + contrast_down
            weighted_factor = (contrast_up - contrast_down) / total
            
            for stage in graph_spec.stages:
                for op in stage.operations:
                    if op.node == "color_grade" and "contrast" in op.parameters:
                        current_val = float(op.parameters["contrast"])
                        # Default neutral contrast is around 0.0, we shift slightly based on weight
                        adjusted_val = 0.1 * weighted_factor
                        op.parameters["contrast"] = round(adjusted_val, 3)
            result.actions.append(f"resolved_contrast_conflict_with_weight_{round(weighted_factor,2)}")

        if result.conflicts:
            graph_spec.metadata.setdefault("prompt_guard", {})
            graph_spec.metadata["prompt_guard"] = result.model_dump()

        return result
