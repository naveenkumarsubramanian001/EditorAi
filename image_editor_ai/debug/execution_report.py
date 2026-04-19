from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

from image_editor_ai.core.node_graph import GraphExecutionResult
from image_editor_ai.core.types import GraphSpec, QualityReport
from image_editor_ai.segmentation.mask_tree import MaskTree


@dataclass
class ExecutionReport:
    planner_decisions: dict[str, Any]
    segmentation_results: dict[str, Any]
    graph_structure: dict[str, Any]
    executed_nodes: list[str]
    skipped_nodes: list[str]
    discriminator: dict[str, Any]
    final_metrics: dict[str, Any]
    safety: dict[str, Any] | None = None


class ExecutionReportBuilder:
    """Builds a JSON execution summary for debugging and observability."""

    def build(
        self,
        prompt: str,
        graph_spec: GraphSpec,
        mask_tree: MaskTree,
        execution: GraphExecutionResult,
        report: QualityReport,
        skipped_nodes: list[str] | None = None,
        planner_metadata: dict[str, Any] | None = None,
        safety: dict[str, Any] | None = None,
    ) -> ExecutionReport:
        executed_nodes = [entry.split("_")[-1] for entry in execution.intermediate.keys()]
        return ExecutionReport(
            planner_decisions={
                "prompt": prompt,
                "metadata": planner_metadata or graph_spec.metadata,
                "stages": len(graph_spec.stages),
            },
            segmentation_results=mask_tree.to_dict(),
            graph_structure={
                "stages": [
                    {
                        "mode": stage.mode,
                        "operations": [
                            {"node": op.node, "target": op.target, "parameters": op.parameters}
                            for op in stage.operations
                        ],
                    }
                    for stage in graph_spec.stages
                ]
            },
            executed_nodes=executed_nodes,
            skipped_nodes=skipped_nodes or [],
            discriminator=asdict(report),
            final_metrics=execution.metrics or {},
            safety=safety or {},
        )

    def save(self, report: ExecutionReport, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "execution_report.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(report), f, indent=2)
        return path
