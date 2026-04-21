from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from typing import Optional

import numpy as np

from image_editor_ai.core.node_graph import GraphExecutionResult, NodeGraphExecutor
from image_editor_ai.core.node_registry import NodeRegistry
from image_editor_ai.debug.segmentation_report import SegmentationReportBuilder
from image_editor_ai.debug.execution_report import ExecutionReportBuilder
from image_editor_ai.discriminator.style_discriminator import StyleDiscriminator
from image_editor_ai.enhancer.real_esrgan_enhancer import BaseEnhancer
from image_editor_ai.perception.context_builder import StructuredContextBuilder
from image_editor_ai.perception.image_stats import ImageStatsExtractor
from image_editor_ai.perception.scene_graph import SceneGraphBuilder
from image_editor_ai.perception.visual_interrogation import VisualInterrogationAgent
from image_editor_ai.planner.planner import PlannerAgent, PlannerInput
from image_editor_ai.planner.vision_transcript import VisionTranscriptExtractor
from image_editor_ai.safety.pipeline_guard import PipelineGuard, PipelineGuardState
from image_editor_ai.segmentation.cache_manager import SegmentationCacheManager
from image_editor_ai.segmentation.mask_classifier import MaskClassifier
from image_editor_ai.segmentation.sam_wrapper import SamModelWrapper
from image_editor_ai.segmentation.tree_builder import SegmentationTreeBuilder
from image_editor_ai.utils.logger import get_logger


@dataclass
class PipelineConfig:
    max_retries: int = 3
    collect_intermediate: bool = True
    artifact_dir: str = "outputs/debug"
    debug_segmentation: bool = False


@dataclass
class PipelineResult:
    final_image: np.ndarray
    best_score: float
    accepted: bool
    attempts: int
    execution: Optional[GraphExecutionResult] = None


class ImageEditorPipeline:
    def __init__(
        self,
        planner: PlannerAgent,
        segmenter: SamModelWrapper,
        classifier: MaskClassifier,
        tree_builder: SegmentationTreeBuilder,
        graph_executor: NodeGraphExecutor,
        enhancer: BaseEnhancer,
        discriminator: StyleDiscriminator,
        transcript_extractor: VisionTranscriptExtractor,
        config: PipelineConfig | None = None,
    ) -> None:
        self.planner = planner
        self.segmenter = segmenter
        self.classifier = classifier
        self.tree_builder = tree_builder
        self.graph_executor = graph_executor
        self.enhancer = enhancer
        self.discriminator = discriminator
        self.transcript_extractor = transcript_extractor
        self.config = config or PipelineConfig()
        self.logger = get_logger("pipeline")
        self.segmentation_cache = SegmentationCacheManager()
        self.execution_report_builder = ExecutionReportBuilder()
        self.segmentation_report_builder = SegmentationReportBuilder()
        self.pipeline_guard = PipelineGuard()
        self.image_stats_extractor = ImageStatsExtractor()
        self.visual_interrogation = VisualInterrogationAgent(max_questions=6)
        self.context_builder = StructuredContextBuilder()
        self.scene_graph_builder = SceneGraphBuilder()
        self.graph_executor.small_mask_area_ratio = self.pipeline_guard.loader.safety_small_mask_area_ratio()
        self._runtime_checked = False

    @classmethod
    def with_registry(
        cls,
        registry: NodeRegistry,
        planner: PlannerAgent,
        enhancer: BaseEnhancer,
        discriminator: StyleDiscriminator,
        max_workers: int = 4,
    ) -> "ImageEditorPipeline":
        return cls(
            planner=planner,
            segmenter=SamModelWrapper(),
            classifier=MaskClassifier(),
            tree_builder=SegmentationTreeBuilder(),
            graph_executor=NodeGraphExecutor(registry=registry, max_workers=max_workers),
            enhancer=enhancer,
            discriminator=discriminator,
            transcript_extractor=VisionTranscriptExtractor(),
        )

    def run(self, image: np.ndarray, prompt: str, image_path: str | None = None) -> PipelineResult:
        self._ensure_runtime_ready()
        image, safety_state = self.pipeline_guard.validate_input(image=image, image_path=image_path)
        transcript = self.transcript_extractor.generate(image)
        self.logger.info("transcript: %s", transcript.to_dict())
        
        # --- SEGMENTATION DRY RUN / PRE-FLIGHT ---
        candidates = self.segmenter.segment(image)
        labeled = self.classifier.classify(candidates, image=image)
        pruned, prune_meta = self.pipeline_guard.mask_pruner.prune(labeled, image.shape)
        safety_state.status_codes.extend(prune_meta.get("status_codes", []))
        safety_state.fallback_actions.extend([f"dropped_masks:{','.join(prune_meta.get('dropped_labels', []))}"] if prune_meta.get("dropped_labels") else [])
        labeled = pruned
        mask_tree = self.tree_builder.build(labeled, image=image)
        seg_check = self.pipeline_guard.segmentation_guard.validate(image=image, candidates=labeled, mask_tree=mask_tree)
        if seg_check.candidates != labeled:
            mask_tree = self.tree_builder.build(seg_check.candidates, image=image)
            labeled = seg_check.candidates
        safety_state.status_codes.extend(seg_check.status_codes)
        safety_state.fallback_actions.extend(seg_check.fallback_actions)
        mask_tree, resolve_meta = self.pipeline_guard.mask_resolver.resolve_tree(mask_tree)
        safety_state.status_codes.extend(resolve_meta.get("status_codes", []))
        safety_state.mask_confidences = {k: float(v.confidence) for k, v in mask_tree.nodes.items()}
        self.segmentation_cache.set(image, labeled, mask_tree)
        self.logger.info("segmentation produced %d masks", len(mask_tree.nodes))
        if self.config.debug_segmentation:
            self.segmentation_report_builder.save(image=image, mask_tree=mask_tree, output_dir=self.config.artifact_dir)

        available_labels = list({k for k in mask_tree.nodes.keys()})
        
        # --- PLANNER EXECUTION ---
        planner_input = self._build_planner_input(
            image=image,
            prompt=prompt,
            available_labels=available_labels,
            transcript=transcript,
        )
        graph_spec = self.planner.plan(planner_input)
        
        # --- GRAPH RESOLUTION ---
        resolution = self.pipeline_guard.subject_resolver.resolve(mask_tree, image.shape)
        graph_spec = self.pipeline_guard.subject_resolver.remap_graph_targets(graph_spec, resolution, prompt)
        safety_state.status_codes.extend(resolution.status_codes)

        graph_spec, quality_report = self.pipeline_guard.apply_quality_guard(graph_spec=graph_spec, image=image, state=safety_state)
        graph_spec = self.pipeline_guard.apply_prompt_guard(graph_spec=graph_spec, prompt=prompt, state=safety_state)
        graph_spec = self.pipeline_guard.enforce_edit_budget(graph_spec=graph_spec, state=safety_state)
        self.logger.info("planner produced %d stages", len(graph_spec.stages))
        self.logger.info("quality guard: poor=%s nodes=%s", quality_report.poor_quality, quality_report.recommended_nodes)

        best_score = -1.0
        best_image = image
        best_execution: Optional[GraphExecutionResult] = None
        best_report = None
        working_graph_spec = deepcopy(graph_spec)

        for attempt in range(1, self.config.max_retries + 1):
            self.logger.info("pipeline attempt %d/%d", attempt, self.config.max_retries)
            if safety_state.tile_mode and self.pipeline_guard.tile_processor.should_tile(working_graph_spec):
                execution = self._execute_tile_mode(working_graph_spec, image, mask_tree, safety_state)
            else:
                execution = self.graph_executor.execute(
                    graph_spec=working_graph_spec,
                    image=image,
                    mask_tree=mask_tree,
                    collect_intermediate=self.config.collect_intermediate,
                )
            enhanced = self.enhancer.enhance(execution.image)
            self.logger.info("enhancer completed")
            report = self.discriminator.evaluate(enhanced, prompt, reference_image=image)
            self.logger.info("discriminator score=%.3f accepted=%s", report.score, report.accepted)

            if report.score > best_score:
                best_score = report.score
                best_image = enhanced
                best_execution = execution
                best_report = report

            if report.accepted:
                if self.config.collect_intermediate:
                    self._write_execution_report(prompt, working_graph_spec, mask_tree, execution, report, accepted=True, safety_state=safety_state)
                return PipelineResult(
                    final_image=enhanced,
                    best_score=report.score,
                    accepted=True,
                    attempts=attempt,
                    execution=execution,
                )

            if attempt < self.config.max_retries:
                feedback = report.__dict__
                if hasattr(self.planner, "refine_plan"):
                    # RECURSIVE PUSH: Re-scan the actively rendered image through the VLM
                    # so the LLM Agent can literally "see" the intermediate frame!
                    transcript = self.transcript_extractor.generate(enhanced)
                    refine_input = self._build_planner_input(
                        image=enhanced,
                        prompt=prompt,
                        available_labels=list(mask_tree.nodes.keys()),
                        transcript=transcript,
                    )
                    working_graph_spec = self.planner.refine_plan(
                        refine_input,
                        working_graph_spec,
                        feedback,
                    )
                else:
                    working_graph_spec = self._adapt_graph_spec_for_retry(working_graph_spec, report)
                mask_tree = self._reuse_or_refresh_segmentation(image, mask_tree)

        if best_execution is not None and best_report is not None and self.config.collect_intermediate:
            self._write_execution_report(prompt, working_graph_spec, mask_tree, best_execution, best_report, accepted=False, safety_state=safety_state)

        return PipelineResult(
            final_image=best_image,
            best_score=best_score,
            accepted=False,
            attempts=self.config.max_retries,
            execution=best_execution,
        )

    def _ensure_runtime_ready(self) -> None:
        if self._runtime_checked:
            return
        registry = self.segmenter._registry
        if registry.loader.dev_mode():
            self._runtime_checked = True
            return
        status = registry.warmup_required_models()
        failed = {k: v for k, v in status.items() if str(v).startswith("error")}
        if failed:
            raise RuntimeError(f"Runtime model readiness failed: {failed}. Run --install_models and --warmup_models")
        self._runtime_checked = True

    def _write_execution_report(
        self,
        prompt: str,
        graph_spec,
        mask_tree,
        execution: GraphExecutionResult,
        report,
        accepted: bool,
        safety_state: PipelineGuardState,
    ) -> None:
        output_dir = self.config.artifact_dir
        report = self.execution_report_builder.build(
            prompt=prompt,
            graph_spec=graph_spec,
            mask_tree=mask_tree,
            execution=execution,
            report=report,
            skipped_nodes=[],
            planner_metadata=getattr(graph_spec, "metadata", {}),
            safety=self.pipeline_guard.to_metadata(safety_state),
        )
        report.final_metrics.update(
            {
                "segmentation_mask_count": float(max(len(mask_tree.nodes) - 1, 0)),
                "runtime_device": self.segmenter._registry.device(),
                "diffusion_node_execution_time_ms": float((execution.metrics or {}).get("diffusion_node_execution_time_ms", 0.0)),
                "model_versions": {
                    "sam_version": self.segmenter._registry.loader.sam_version(),
                    "sam_v3_model": self.segmenter._registry.loader.sam_v3_model_name(),
                    "clip_model": self.segmenter._registry.loader.clip_model_name(),
                    "diffusion_model": self.segmenter._registry.loader.diffusion_model_name(),
                },
            }
        )
        try:
            import torch

            if hasattr(torch, "mps") and self.segmenter._registry.device() == "mps":
                report.final_metrics["mps_memory_bytes"] = float(torch.mps.current_allocated_memory())
        except Exception:
            pass
        self.execution_report_builder.save(report, output_dir)

    def _split_graph_by_target(self, graph_spec) -> tuple:
        """Split GraphSpec into (masked_spec, global_spec).

        masked_spec contains all stages/operations where any op targets a non-global
        mask label.  global_spec contains only pure-global stages.  This split
        guarantees that mask-targeted nodes always run on the full image with the
        real mask tree, while the tile processor only ever receives global-only work.
        """
        from copy import deepcopy
        from image_editor_ai.core.types import GraphSpec, GraphStage

        masked_stages: list = []
        global_stages: list = []

        for stage in graph_spec.stages:
            has_masked = any(op.target != "global" for op in stage.operations)
            has_global = any(op.target == "global" for op in stage.operations)

            if has_masked and has_global:
                # Mixed stage: split ops into two sub-stages so each runs in the right path.
                masked_ops = [op for op in stage.operations if op.target != "global"]
                global_ops = [op for op in stage.operations if op.target == "global"]
                masked_stages.append(GraphStage(mode=stage.mode, operations=masked_ops))
                global_stages.append(GraphStage(mode=stage.mode, operations=global_ops))
            elif has_masked:
                masked_stages.append(deepcopy(stage))
            else:
                global_stages.append(deepcopy(stage))

        masked_spec = GraphSpec(stages=masked_stages, metadata=dict(graph_spec.metadata))
        global_spec = GraphSpec(stages=global_stages, metadata=dict(graph_spec.metadata))
        return masked_spec, global_spec

    def _execute_tile_mode(self, graph_spec, image: np.ndarray, mask_tree, safety_state: PipelineGuardState) -> GraphExecutionResult:
        """Execute graph in tile mode while preserving mask-targeted node correctness.

        Masked nodes run once on the full image with the real mask tree.
        Only purely global nodes are tiled.  This prevents the mask-tree=None
        bug that caused face_brightness / vibrance to apply globally to every tile.
        """
        from image_editor_ai.core.node_graph import GraphExecutionResult

        masked_spec, global_spec = self._split_graph_by_target(graph_spec)
        intermediate: dict = {}
        metrics: dict = {"tile_mode_enabled": True}

        # --- Phase 1: run mask-targeted nodes on the full image ---
        current = image
        if masked_spec.stages:
            masked_result = self.graph_executor.execute(
                graph_spec=masked_spec,
                image=current,
                mask_tree=mask_tree,
                collect_intermediate=self.config.collect_intermediate,
            )
            current = masked_result.image
            intermediate.update(masked_result.intermediate)
            metrics["masked_nodes_count"] = float(
                sum(len(s.operations) for s in masked_spec.stages)
            )
            self.logger.info(
                "tile_mode masked phase complete stages=%d", len(masked_spec.stages)
            )
        else:
            metrics["masked_nodes_count"] = 0.0

        # --- Phase 2: run global-only nodes through the tile processor ---
        if global_spec.stages:
            # Count tiles for reporting
            h, w = current.shape[:2]
            tcfg = self.pipeline_guard.tile_processor.config
            tiles_y = max(1, (h + tcfg.tile_size - tcfg.overlap - 1) // (tcfg.tile_size - tcfg.overlap))
            tiles_x = max(1, (w + tcfg.tile_size - tcfg.overlap - 1) // (tcfg.tile_size - tcfg.overlap))
            metrics["tile_count"] = float(tiles_x * tiles_y)
            metrics["tile_overlap"] = float(tcfg.overlap)
            metrics["global_nodes_count"] = float(
                sum(len(s.operations) for s in global_spec.stages)
            )

            def tile_fn(patch: "np.ndarray", tile_row: int = 0, tile_col: int = 0) -> "np.ndarray":
                # Inject tile-position seed offset so noise-generating nodes
                # (e.g. color_grade grain) produce spatially coherent patterns
                # across adjacent tiles instead of independent random fields.
                from copy import deepcopy
                seeded_spec = deepcopy(global_spec)
                seed_offset = tile_row * 10000 + tile_col * 1000
                for stage in seeded_spec.stages:
                    for op in stage.operations:
                        op.parameters["_tile_seed_offset"] = seed_offset
                result = self.graph_executor.execute(
                    graph_spec=seeded_spec,
                    image=patch,
                    mask_tree=None,   # safe: all ops here target "global"
                    collect_intermediate=False,
                )
                return result.image

            current = self.pipeline_guard.tile_processor.process(current, tile_fn)
            self.logger.info(
                "tile_mode global phase complete stages=%d tiles_approx=%dx%d",
                len(global_spec.stages), tiles_y, tiles_x,
            )
        else:
            metrics["global_nodes_count"] = 0.0
            metrics["tile_count"] = 0.0
            metrics["tile_overlap"] = 0.0

        safety_state.fallback_actions.append("tile_processing_applied")
        return GraphExecutionResult(image=current, intermediate=intermediate, metrics=metrics)

    def _adapt_graph_spec_for_retry(self, graph_spec, report):
        adapted = deepcopy(graph_spec)
        clip_factor = 0.5 if getattr(report, "saturation_clip_pct", 0.0) > 4.0 else 0.75
        color_safe = getattr(report, "color_stability", 1.0) > 0.7

        for stage in adapted.stages:
            for op in stage.operations:
                params = op.parameters
                if op.node in {"vibrance", "face_brightness", "exposure_adjust", "skin_smoothing"}:
                    if "value" in params:
                        params["value"] = float(params["value"]) * clip_factor
                    if "strength" in params:
                        params["strength"] = float(params["strength"]) * clip_factor
                if op.node == "color_grade" and not color_safe:
                    params["strength"] = float(params.get("strength", 0.05)) * 0.5
                    params["style"] = "neutral"
        return adapted

    def _reuse_or_refresh_segmentation(self, image: np.ndarray, current_tree) -> object:
        cached = self.segmentation_cache.get(image)
        if cached and cached.get("tree") is not None:
            return cached["tree"]
        candidates = self.segmenter.segment(image)
        labeled = self.classifier.classify(candidates, image=image)
        tree = self.tree_builder.build(labeled, image=image)
        self.segmentation_cache.set(image, labeled, tree)
        return tree

    def _build_planner_input(self, image: np.ndarray, prompt: str, available_labels: list[str], transcript) -> PlannerInput:
        image_stats = self.image_stats_extractor.extract(image)
        interrogation = self.visual_interrogation.interrogate(
            image=image,
            prompt=prompt,
            transcript_summary=transcript.summary_text(),
            image_stats=image_stats,
        )
        scene_graph = self.scene_graph_builder.build(transcript.summary_text(), available_labels)
        structured_context = self.context_builder.build(
            transcript_summary=transcript.summary_text(),
            interrogation=interrogation,
            image_stats=image_stats,
            available_labels=available_labels,
            scene_graph=scene_graph,
        )
        return PlannerInput(
            prompt=prompt,
            transcript=transcript,
            structured_context=structured_context,
            image_stats=image_stats,
            interrogation_result=interrogation,
            available_labels=available_labels,
        )
