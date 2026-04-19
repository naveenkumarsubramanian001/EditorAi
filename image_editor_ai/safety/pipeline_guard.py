from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from image_editor_ai.core.types import GraphSpec
from image_editor_ai.models.model_loader import ModelLoader
from image_editor_ai.planner.prompt_guard import PromptGuard
from image_editor_ai.processing.tile_processor import TileProcessor
from image_editor_ai.processing.tile_processor import TileProcessorConfig
from image_editor_ai.safety.edit_budget import EditBudgetConfig, EditBudgetGuard
from image_editor_ai.safety.image_quality import ImageQualityAssessor, ImageQualityConfig, ImageQualityReport
from image_editor_ai.safety.input_validator import InputValidator, InputValidatorConfig
from image_editor_ai.safety.segmentation_guard import SegmentationGuard, SegmentationGuardConfig
from image_editor_ai.segmentation.mask_pruning import MaskPruner, MaskPruningConfig
from image_editor_ai.segmentation.mask_resolver import MaskResolver
from image_editor_ai.segmentation.subject_resolver import SubjectResolver
from image_editor_ai.segmentation.sam_segmenter import CandidateMask
from image_editor_ai.segmentation.mask_tree import MaskTree


@dataclass
class PipelineGuardState:
    status_codes: list[str] = field(default_factory=list)
    fallback_actions: list[str] = field(default_factory=list)
    mask_confidences: dict[str, float] = field(default_factory=dict)
    quality_metrics: dict[str, float] = field(default_factory=dict)
    edge_case_triggers: list[str] = field(default_factory=list)
    tile_mode: bool = False


class PipelineGuard:
    def __init__(self, loader: ModelLoader | None = None) -> None:
        self.loader = loader or ModelLoader()
        in_cfg = self.loader.safety_input()
        q_cfg = self.loader.safety_quality()
        s_cfg = self.loader.safety_segmentation()
        e_cfg = self.loader.safety_edit_budget()
        t_cfg = self.loader.safety_tile()

        self.input_validator = InputValidator(
            InputValidatorConfig(
                min_resolution=int(in_cfg.get("min_resolution", 512)),
                max_resolution=int(in_cfg.get("max_resolution", 4096)),
                corruption_threshold=float(in_cfg.get("corruption_threshold", 0.01)),
            )
        )
        self.quality_assessor = ImageQualityAssessor(
            ImageQualityConfig(
                blur_threshold=float(q_cfg.get("blur_threshold", 80.0)),
                noise_threshold=float(q_cfg.get("noise_threshold", 18.0)),
                blockiness_threshold=float(q_cfg.get("blockiness_threshold", 16.0)),
                dynamic_range_threshold=float(q_cfg.get("dynamic_range_threshold", 40.0)),
            )
        )
        self.prompt_guard = PromptGuard()
        self.segmentation_guard = SegmentationGuard(
            SegmentationGuardConfig(
                min_subject_area_ratio=float(s_cfg.get("min_subject_area_ratio", 0.01)),
                min_confidence=float(s_cfg.get("min_confidence", 0.45)),
            )
        )
        self.mask_pruner = MaskPruner(
            MaskPruningConfig(
                min_area_ratio=float(s_cfg.get("prune_min_area_ratio", 0.005)),
                top_k_objects=int(s_cfg.get("top_k_objects", 5)),
            )
        )
        self.mask_resolver = MaskResolver()
        self.subject_resolver = SubjectResolver()
        self.edit_budget = EditBudgetGuard(
            EditBudgetConfig(
                max_exposure_adjustment=float(e_cfg.get("max_exposure_adjustment", 0.22)),
                max_saturation_change=float(e_cfg.get("max_saturation_change", 0.25)),
                max_color_shift=float(e_cfg.get("max_color_shift", 0.2)),
            )
        )
        self.tile_processor = TileProcessor(
            TileProcessorConfig(
                tile_size=int(t_cfg.get("tile_size", 1024)),
                overlap=int(t_cfg.get("overlap", 64)),
            )
        )

    def validate_input(self, image: np.ndarray, image_path: str | None = None) -> tuple[np.ndarray, PipelineGuardState]:
        state = PipelineGuardState()
        vr = self.input_validator.validate(image=image, image_path=image_path)
        state.status_codes.extend(vr.status_codes)
        state.fallback_actions.extend(vr.fallback_actions)
        state.tile_mode = vr.tile_mode
        if not vr.accepted:
            state.edge_case_triggers.append("INPUT_REJECTED")
            raise ValueError(f"Input validation failed: {vr.status_codes}")
        return vr.image, state

    def apply_quality_guard(self, graph_spec: GraphSpec, image: np.ndarray, state: PipelineGuardState) -> tuple[GraphSpec, ImageQualityReport]:
        qr = self.quality_assessor.assess(image)
        state.quality_metrics = {
            "blur_score": qr.blur_score,
            "noise_level": qr.noise_level,
            "compression_artifacts": qr.compression_artifacts,
            "dynamic_range": qr.dynamic_range,
        }
        state.status_codes.extend(qr.status_codes)
        if qr.poor_quality:
            state.edge_case_triggers.append("LOW_IMAGE_QUALITY")
        graph_spec = self.quality_assessor.inject_restoration_nodes(graph_spec, qr)
        return graph_spec, qr

    def apply_prompt_guard(self, graph_spec: GraphSpec, prompt: str, state: PipelineGuardState) -> GraphSpec:
        result = self.prompt_guard.detect_and_resolve(prompt, graph_spec)
        if result.conflicts:
            state.edge_case_triggers.append("PROMPT_CONFLICT")
            state.status_codes.extend(result.conflicts)
            state.fallback_actions.extend(result.actions)
        return graph_spec

    def guard_segmentation(
        self,
        image: np.ndarray,
        candidates: list[CandidateMask],
        mask_tree: MaskTree,
        prompt: str,
        graph_spec: GraphSpec,
        state: PipelineGuardState,
    ) -> tuple[list[CandidateMask], MaskTree, GraphSpec]:
        pruned, prune_meta = self.mask_pruner.prune(candidates, image.shape)
        state.status_codes.extend(prune_meta.get("status_codes", []))
        if prune_meta.get("dropped_labels"):
            state.edge_case_triggers.append("MASK_PRUNING")

        seg_result = self.segmentation_guard.validate(image=image, candidates=pruned, mask_tree=mask_tree)
        state.status_codes.extend(seg_result.status_codes)
        state.fallback_actions.extend(seg_result.fallback_actions)
        if seg_result.status_codes:
            state.edge_case_triggers.append("SEGMENTATION_GUARD")

        resolved_tree, resolve_meta = self.mask_resolver.resolve_tree(mask_tree)
        state.status_codes.extend(resolve_meta.get("status_codes", []))
        if int(resolve_meta.get("conflicts_resolved", 0)) > 0:
            state.edge_case_triggers.append("MASK_OVERLAP")

        subject_resolution = self.subject_resolver.resolve(resolved_tree, image.shape)
        graph_spec = self.subject_resolver.remap_graph_targets(graph_spec, subject_resolution, prompt)
        state.status_codes.extend(subject_resolution.status_codes)

        return seg_result.candidates, resolved_tree, graph_spec

    def enforce_edit_budget(self, graph_spec: GraphSpec, state: PipelineGuardState) -> GraphSpec:
        graph_spec, budget_meta = self.edit_budget.enforce(graph_spec)
        if budget_meta.get("actions"):
            state.status_codes.append("EDIT_BUDGET_APPLIED")
            state.fallback_actions.extend(list(budget_meta.get("actions", [])))
        return graph_spec

    def to_metadata(self, state: PipelineGuardState) -> dict[str, Any]:
        return {
            "status_codes": state.status_codes,
            "fallback_actions": state.fallback_actions,
            "mask_confidences": state.mask_confidences,
            "quality_metrics": state.quality_metrics,
            "edge_case_triggers": state.edge_case_triggers,
            "tile_mode": state.tile_mode,
        }
