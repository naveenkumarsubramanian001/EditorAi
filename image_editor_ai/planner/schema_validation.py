from __future__ import annotations

from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field, ValidationError

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec


class NodeSpecModel(BaseModel):
    node_type: str
    target: str = "global"
    params: Dict[str, Any] = Field(default_factory=dict)


class SegmentEditSchema(BaseModel):
    segment_name: str
    edit_type: Literal["color_scale", "diffusion"]
    nodes: List[NodeSpecModel]


class AdvancedPlanSchemaModel(BaseModel):
    context_of_image: str
    global_edits: List[NodeSpecModel]
    segment_edits: List[SegmentEditSchema]
    final_touchups: List[NodeSpecModel]


class EditGraphSchemaValidator:
    """Validates advanced planner reasoning dictionary and converts to sequential GraphSpec."""

    def __init__(self, schema_path: str | None = None) -> None:
        self.schema_path = schema_path

    def validate(self, data: dict[str, Any]) -> tuple[bool, str | None]:
        if not isinstance(data, dict):
            return False, "Data must be a dictionary."
        try:
            AdvancedPlanSchemaModel.model_validate(data)
            return True, None
        except ValidationError as e:
            return False, str(e)
        except Exception as exc:
            return False, str(exc)

    def to_graph_spec(self, data: dict[str, Any]) -> GraphSpec:
        validated_data = AdvancedPlanSchemaModel.model_validate(data)
        
        stages: list[GraphStage] = []
        
        # 1. Global Edits (Serial)
        for node in validated_data.global_edits:
            stages.append(GraphStage(mode="serial", operations=[
                OperationSpec(node=node.node_type, target=node.target, parameters=node.params)
            ]))
            
        # 2. Segment Edits (Parallel across different segments)
        if validated_data.segment_edits:
            segment_ops: list[OperationSpec] = []
            for seg in validated_data.segment_edits:
                for node in seg.nodes:
                    segment_ops.append(
                        OperationSpec(node=node.node_type, target=seg.segment_name, parameters=node.params)
                    )
            if segment_ops:
                stages.append(GraphStage(mode="parallel", operations=segment_ops))
                
        # 3. Final Touchups (Serial)
        for node in validated_data.final_touchups:
            stages.append(GraphStage(mode="serial", operations=[
                OperationSpec(node=node.node_type, target=node.target, parameters=node.params)
            ]))

        return GraphSpec(stages=stages, metadata={
            "schema_validated": True, 
            "context_of_image": validated_data.context_of_image
        })

    def from_graph_spec(self, graph_spec: GraphSpec) -> dict[str, Any]:
        # Provide a safe minimal rollback mock as going backwards from generic 
        # graph spec to advanced reasoning is not uniquely determined.
        return AdvancedPlanSchemaModel(
            context_of_image="Mapped from inverse generic GraphSpec.",
            global_edits=[],
            segment_edits=[],
            final_touchups=[]
        ).model_dump()
