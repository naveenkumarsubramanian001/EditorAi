from __future__ import annotations

import json
import os
from typing import Any

from image_editor_ai.core.types import GraphSpec
from image_editor_ai.segmentation.mask_tree import MaskTree


class GraphVisualizer:
    """Exports execution and segmentation structures for observability."""

    def export_pipeline_graph_dot(self, graph_spec: GraphSpec, output_path: str) -> None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        lines = ["digraph PipelineGraph {"]
        lines.append("  rankdir=LR;")

        node_idx = 0
        last_tail: str | None = None
        for stage_idx, stage in enumerate(graph_spec.stages):
            if stage.mode == "serial":
                for op in stage.operations:
                    current = f"n{node_idx}"
                    lines.append(f'  {current} [label="{op.node} ({op.target})"];')
                    if last_tail is not None:
                        lines.append(f"  {last_tail} -> {current};")
                    last_tail = current
                    node_idx += 1
            else:
                parallel_nodes: list[str] = []
                for op in stage.operations:
                    current = f"n{node_idx}"
                    lines.append(f'  {current} [label="{op.node} ({op.target})", shape=box];')
                    parallel_nodes.append(current)
                    if last_tail is not None:
                        lines.append(f"  {last_tail} -> {current};")
                    node_idx += 1
                if parallel_nodes:
                    join = f"j{stage_idx}"
                    lines.append(f'  {join} [label="parallel_join", shape=diamond];')
                    for p in parallel_nodes:
                        lines.append(f"  {p} -> {join};")
                    last_tail = join

        lines.append("}")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def export_segmentation_tree_dot(self, mask_tree: MaskTree, output_path: str) -> None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        lines = ["digraph SegmentationTree {"]
        lines.append("  rankdir=TB;")

        for label, node in mask_tree.nodes.items():
            bbox_text = f"{node.bbox[0]},{node.bbox[1]},{node.bbox[2]},{node.bbox[3]}"
            lines.append(f'  "{label}" [label="{label}\\n{bbox_text}"];')
            if node.parent is not None:
                lines.append(f'  "{node.parent}" -> "{label}";')

        lines.append("}")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def save_execution_log(self, execution_log: list[dict[str, Any]], output_path: str) -> None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(execution_log, f, indent=2)
