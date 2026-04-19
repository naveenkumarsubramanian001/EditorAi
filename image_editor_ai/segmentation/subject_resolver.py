from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from image_editor_ai.core.types import GraphSpec
from image_editor_ai.segmentation.mask_tree import MaskTree


@dataclass
class SubjectResolution:
    primary_subject: str | None
    secondary_subjects: list[str] = field(default_factory=list)
    status_codes: list[str] = field(default_factory=list)


class SubjectResolver:
    def resolve(self, mask_tree: MaskTree, image_shape: tuple[int, int, int]) -> SubjectResolution:
        h, w = image_shape[:2]
        cx, cy = w * 0.5, h * 0.5
        candidates: list[tuple[str, float]] = []

        for label, node in mask_tree.nodes.items():
            if label == "root":
                continue
            if not any(k in label for k in ("subject", "person", "face", "skin", "hair", "clothes")):
                continue
            area = max(int((node.mask > 0).sum()), 1)
            x0, y0, x1, y1 = node.bbox
            mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            center_dist = ((mx - cx) ** 2 + (my - cy) ** 2) ** 0.5
            center_score = 1.0 - min(center_dist / max((w**2 + h**2) ** 0.5, 1.0), 1.0)
            score = area * (0.7 + 0.3 * center_score)
            candidates.append((label, float(score)))

        if not candidates:
            return SubjectResolution(primary_subject=None, secondary_subjects=[], status_codes=["NO_SUBJECTS_DETECTED"])

        candidates.sort(key=lambda x: x[1], reverse=True)
        primary = candidates[0][0]
        secondary = [label for label, _ in candidates[1:]]
        status = ["MULTI_SUBJECT" if len(candidates) > 1 else "SINGLE_SUBJECT"]
        return SubjectResolution(primary_subject=primary, secondary_subjects=secondary, status_codes=status)

    def remap_graph_targets(self, graph_spec: GraphSpec, resolution: SubjectResolution, prompt: str) -> GraphSpec:
        if resolution.primary_subject is None:
            return graph_spec

        prompt_l = prompt.lower()
        apply_all = any(x in prompt_l for x in ("all people", "everyone", "all subjects"))

        for stage in graph_spec.stages:
            expanded_ops = []
            for op in stage.operations:
                if op.target == "subject":
                    op.target = resolution.primary_subject
                if apply_all and op.target == resolution.primary_subject and resolution.secondary_subjects:
                    expanded_ops.append(op)
                    for sec in resolution.secondary_subjects:
                        clone = type(op)(node=op.node, target=sec, parameters=dict(op.parameters))
                        expanded_ops.append(clone)
                else:
                    expanded_ops.append(op)
            stage.operations = expanded_ops

        graph_spec.metadata.setdefault("subject_resolution", {})
        graph_spec.metadata["subject_resolution"] = {
            "primary_subject": resolution.primary_subject,
            "secondary_subjects": resolution.secondary_subjects,
            "status_codes": resolution.status_codes,
            "apply_all": apply_all,
        }
        return graph_spec
