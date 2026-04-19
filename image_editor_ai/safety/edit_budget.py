from __future__ import annotations

from dataclasses import dataclass

from image_editor_ai.core.types import GraphSpec


@dataclass
class EditBudgetConfig:
    max_exposure_adjustment: float = 0.22
    max_saturation_change: float = 0.25
    max_color_shift: float = 0.2


class EditBudgetGuard:
    def __init__(self, config: EditBudgetConfig | None = None) -> None:
        self.config = config or EditBudgetConfig()

    def enforce(self, graph_spec: GraphSpec) -> tuple[GraphSpec, dict[str, object]]:
        exposure_sum = 0.0
        saturation_sum = 0.0
        color_shift_sum = 0.0
        actions: list[str] = []

        for stage in graph_spec.stages:
            for op in stage.operations:
                params = op.parameters
                if op.node == "exposure_adjust":
                    value = float(params.get("value", 0.0))
                    next_sum = exposure_sum + value
                    if abs(next_sum) > self.config.max_exposure_adjustment:
                        capped = self.config.max_exposure_adjustment if next_sum > 0 else -self.config.max_exposure_adjustment
                        params["value"] = capped - exposure_sum
                        actions.append("capped_exposure_adjustment")
                    exposure_sum += float(params.get("value", 0.0))

                if op.node in {"vibrance", "color_grade"}:
                    sat_val = float(params.get("saturation", params.get("value", 0.0)))
                    next_sat = saturation_sum + sat_val
                    if abs(next_sat) > self.config.max_saturation_change:
                        capped = self.config.max_saturation_change if next_sat > 0 else -self.config.max_saturation_change
                        if "saturation" in params:
                            params["saturation"] = capped - saturation_sum
                        elif "value" in params:
                            params["value"] = capped - saturation_sum
                        actions.append("capped_saturation_change")
                    saturation_sum += float(params.get("saturation", params.get("value", 0.0)))

                if op.node == "color_grade" and isinstance(params.get("color_shift"), list):
                    shift = params.get("color_shift", [0.0, 0.0, 0.0])
                    mag = float(sum(abs(float(v)) for v in shift) / 3.0)
                    next_shift = color_shift_sum + mag
                    if next_shift > self.config.max_color_shift:
                        scale = self.config.max_color_shift / max(next_shift, 1e-6)
                        params["color_shift"] = [float(v) * scale for v in shift]
                        actions.append("capped_color_shift")
                    color_shift_sum += float(sum(abs(float(v)) for v in params.get("color_shift", [0.0, 0.0, 0.0])) / 3.0)

        graph_spec.metadata.setdefault("edit_budget", {})
        graph_spec.metadata["edit_budget"] = {
            "actions": actions,
            "exposure_sum": exposure_sum,
            "saturation_sum": saturation_sum,
            "color_shift_sum": color_shift_sum,
        }
        return graph_spec, graph_spec.metadata["edit_budget"]
