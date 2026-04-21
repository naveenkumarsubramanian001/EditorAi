from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any, TypedDict

import numpy as np

from image_editor_ai.core.node_graph import NodeGraphExecutor
from image_editor_ai.core.node_registry import NodeRegistry
from image_editor_ai.debug.graph_visualizer import GraphVisualizer
from image_editor_ai.discriminator.style_discriminator import StyleDiscriminator
from image_editor_ai.enhancer.real_esrgan_enhancer import BaseEnhancer
from image_editor_ai.orchestrator.langchain_tools import EditorToolset, ToolRuntime
from image_editor_ai.perception.context_builder import StructuredContextBuilder
from image_editor_ai.perception.image_stats import ImageStatsExtractor
from image_editor_ai.perception.scene_graph import SceneGraphBuilder
from image_editor_ai.perception.visual_interrogation import VisualInterrogationAgent
from image_editor_ai.planner.planner import PlannerAgent, PlannerInput
from image_editor_ai.planner.schema_validation import EditGraphSchemaValidator
from image_editor_ai.planner.vision_transcript import VisionTranscriptExtractor
from image_editor_ai.safety.pipeline_guard import PipelineGuard, PipelineGuardState
from image_editor_ai.segmentation.mask_classifier import MaskClassifier
from image_editor_ai.segmentation.mask_tree import MaskTree
from image_editor_ai.segmentation.cache_manager import SegmentationCacheManager
from image_editor_ai.segmentation.sam_wrapper import SamModelWrapper
from image_editor_ai.segmentation.tree_builder import SegmentationTreeBuilder
from image_editor_ai.utils.image_utils import load_image, save_image
from image_editor_ai.utils.logger import get_logger


class PipelineState(TypedDict, total=False):
    image_path: str
    prompt: str
    output_dir: str
    debug: bool
    retry_count: int
    max_retries: int
    loaded_image: np.ndarray
    transcript: dict[str, Any]
    edit_graph: dict[str, Any]
    graph_spec: Any
    mask_tree: MaskTree
    edited_image: np.ndarray
    execution_result: Any
    enhanced_image: np.ndarray
    quality_report: dict[str, Any]
    accepted: bool
    output_path: str
    execution_log: list[dict[str, Any]]
    safety_state: PipelineGuardState


@dataclass
class LangGraphPipelineConfig:
    max_retries: int = 3
    debug: bool = False
    artifact_dir: str = "outputs/debug"


@dataclass
class LangGraphImageEditorPipeline:
    planner: PlannerAgent
    segmenter: SamModelWrapper
    classifier: MaskClassifier
    tree_builder: SegmentationTreeBuilder
    executor: NodeGraphExecutor
    enhancer: BaseEnhancer
    discriminator: StyleDiscriminator
    transcript_extractor: VisionTranscriptExtractor
    schema_validator: EditGraphSchemaValidator = field(default_factory=EditGraphSchemaValidator)
    config: LangGraphPipelineConfig = field(default_factory=LangGraphPipelineConfig)

    def __post_init__(self) -> None:
        self.logger = get_logger("langgraph")
        self.visualizer = GraphVisualizer()
        self.segmentation_cache = SegmentationCacheManager()
        self.pipeline_guard = PipelineGuard()
        self.image_stats_extractor = ImageStatsExtractor()
        self.visual_interrogation = VisualInterrogationAgent(max_questions=6)
        self.context_builder = StructuredContextBuilder()
        self.scene_graph_builder = SceneGraphBuilder()
        self.executor.small_mask_area_ratio = self.pipeline_guard.loader.safety_small_mask_area_ratio()
        self.toolset = EditorToolset(
            ToolRuntime(
                planner=self.planner,
                transcript_extractor=self.transcript_extractor,
                sam_wrapper=self.segmenter,
                classifier=self.classifier,
                tree_builder=self.tree_builder,
                node_executor=self.executor,
                enhancer=self.enhancer,
                discriminator=self.discriminator,
                schema_validator=self.schema_validator,
            )
        )
        self._runtime_checked = False

    @classmethod
    def with_registry(
        cls,
        registry: NodeRegistry,
        planner: PlannerAgent,
        enhancer: BaseEnhancer,
        discriminator: StyleDiscriminator,
        max_workers: int = 4,
        config: LangGraphPipelineConfig | None = None,
    ) -> "LangGraphImageEditorPipeline":
        return cls(
            planner=planner,
            segmenter=SamModelWrapper(),
            classifier=MaskClassifier(),
            tree_builder=SegmentationTreeBuilder(),
            executor=NodeGraphExecutor(registry=registry, max_workers=max_workers),
            enhancer=enhancer,
            discriminator=discriminator,
            transcript_extractor=VisionTranscriptExtractor(),
            config=config or LangGraphPipelineConfig(),
        )

    def run(self, image_path: str, prompt: str, output_dir: str) -> PipelineState:
        self._ensure_runtime_ready()
        graph = self._build_graph()
        initial_state: PipelineState = {
            "image_path": image_path,
            "prompt": prompt,
            "output_dir": output_dir,
            "debug": self.config.debug,
            "retry_count": 0,
            "max_retries": self.config.max_retries,
            "execution_log": [],
        }
        return graph.invoke(initial_state)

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

    def _build_graph(self) -> Any:
        try:
            from langgraph.graph import END, StateGraph
        except Exception as exc:
            raise RuntimeError("LangGraph is not installed. Install langgraph to use graph orchestration.") from exc

        graph = StateGraph(PipelineState)
        graph.add_node("LoadImage", self._load_image)
        graph.add_node("GenerateTranscript", self._generate_transcript)
        graph.add_node("PlannerAgent", self._planner_agent)
        graph.add_node("SegmentationEngine", self._segmentation_engine)
        graph.add_node("NodeGraphExecutor", self._node_graph_executor)
        graph.add_node("EnhancerStage", self._enhancer_stage)
        graph.add_node("DiscriminatorStage", self._discriminator_stage)
        graph.add_node("OutputWriter", self._output_writer)

        graph.set_entry_point("LoadImage")
        graph.add_edge("LoadImage", "GenerateTranscript")
        graph.add_edge("GenerateTranscript", "PlannerAgent")
        graph.add_edge("PlannerAgent", "SegmentationEngine")
        graph.add_edge("SegmentationEngine", "NodeGraphExecutor")
        graph.add_edge("NodeGraphExecutor", "EnhancerStage")
        graph.add_edge("EnhancerStage", "DiscriminatorStage")

        graph.add_conditional_edges(
            "DiscriminatorStage",
            self._routing_after_discriminator,
            {
                "retry": "NodeGraphExecutor",
                "output": "OutputWriter",
            },
        )
        graph.add_edge("OutputWriter", END)

        return graph.compile()

    def _load_image(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        image = load_image(state["image_path"])
        image, safety_state = self.pipeline_guard.validate_input(image=image, image_path=state.get("image_path"))
        self._log_step(state, "LoadImage", start, {"shape": list(image.shape), "safety": safety_state.status_codes})
        return {"loaded_image": image, "safety_state": safety_state}

    def _generate_transcript(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        transcript = self.transcript_extractor.generate(state["loaded_image"])
        payload = transcript.to_dict()
        self.logger.info("transcript generated: %s", payload)
        self._log_step(state, "GenerateTranscript", start, payload)
        return {"transcript": payload}

    def _planner_agent(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        transcript_obj = self.transcript_extractor.generate(state["loaded_image"])
        planner_input = self._build_planner_input(
            image=state["loaded_image"],
            prompt=state["prompt"],
            transcript=transcript_obj,
            available_labels=["global"],
        )
        graph_spec = self.planner.plan(planner_input)
        safety_state = state.get("safety_state", PipelineGuardState())
        graph_spec, quality_report = self.pipeline_guard.apply_quality_guard(
            graph_spec=graph_spec,
            image=state["loaded_image"],
            state=safety_state,
        )
        graph_spec = self.pipeline_guard.apply_prompt_guard(graph_spec=graph_spec, prompt=state["prompt"], state=safety_state)
        graph_spec = self.pipeline_guard.enforce_edit_budget(graph_spec=graph_spec, state=safety_state)
        edit_graph = self.schema_validator.from_graph_spec(graph_spec)

        valid, err = self.schema_validator.validate(edit_graph)
        if not valid:
            raise ValueError(f"planner output failed schema validation: {err}")

        if state.get("debug"):
            dot_path = os.path.join(self.config.artifact_dir, "pipeline_graph.dot")
            self.visualizer.export_pipeline_graph_dot(graph_spec, dot_path)

        self.logger.info("planner produced %d stages", len(graph_spec.stages))
        self._log_step(
            state,
            "PlannerAgent",
            start,
            {
                "stages": len(graph_spec.stages),
                "quality_nodes": quality_report.recommended_nodes,
                "guard_status": safety_state.status_codes,
            },
        )
        return {"graph_spec": graph_spec, "edit_graph": edit_graph, "safety_state": safety_state}

    def _segmentation_engine(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        image = state["loaded_image"]
        safety_state = state.get("safety_state", PipelineGuardState())
        graph_spec = state["graph_spec"]
        cached = self.segmentation_cache.get(image)
        if cached is not None:
            candidates = cached["candidates"]
            labeled = candidates
            mask_tree = cached.get("tree")
        else:
            candidates = self.segmenter.segment(image)
            labeled = self.classifier.classify(candidates, image=image)
            mask_tree = self.tree_builder.build(labeled, image=image)
            self.segmentation_cache.set(image, labeled, mask_tree)

        if mask_tree is None:
            labeled = self.classifier.classify(candidates, image=image)
            mask_tree = self.tree_builder.build(labeled, image=image)
            self.segmentation_cache.set(image, labeled, mask_tree)

        guard_candidates, guard_tree, guarded_graph = self.pipeline_guard.guard_segmentation(
            image=image,
            candidates=labeled,
            mask_tree=mask_tree,
            prompt=state["prompt"],
            graph_spec=graph_spec,
            state=safety_state,
        )
        if guard_candidates != labeled:
            mask_tree = self.tree_builder.build(guard_candidates, image=image)
            guard_tree, _ = self.pipeline_guard.mask_resolver.resolve_tree(mask_tree)
            self.segmentation_cache.set(image, guard_candidates, guard_tree)
        mask_tree = guard_tree
        safety_state.mask_confidences = {k: float(v.confidence) for k, v in mask_tree.nodes.items()}

        if state.get("debug"):
            dot_path = os.path.join(self.config.artifact_dir, "segmentation_tree.dot")
            self.visualizer.export_segmentation_tree_dot(mask_tree, dot_path)
            self._save_segmentation_overlay(image, mask_tree)

        self.logger.info("segmentation produced %d nodes", len(mask_tree.nodes))
        self._log_step(state, "SegmentationEngine", start, {"nodes": len(mask_tree.nodes), "guard": safety_state.status_codes})
        return {"mask_tree": mask_tree, "graph_spec": guarded_graph, "safety_state": safety_state}

    def _node_graph_executor(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        graph_spec = state["graph_spec"]
        image = state["loaded_image"]
        tree = state["mask_tree"]
        safety_state = state.get("safety_state", PipelineGuardState())

        if safety_state.tile_mode and self.pipeline_guard.tile_processor.should_tile(graph_spec):
            execution = self._execute_tile_mode(graph_spec=graph_spec, image=image, safety_state=safety_state)
        else:
            execution = self.executor.execute(
                graph_spec=graph_spec,
                image=image,
                mask_tree=tree,
                collect_intermediate=True,
            )

        if state.get("debug"):
            self._save_node_outputs(execution.intermediate)

        self.logger.info("node graph executed; intermediate=%d", len(execution.intermediate))
        self._log_step(state, "NodeGraphExecutor", start, {"intermediate": len(execution.intermediate), "tile_mode": safety_state.tile_mode})
        return {"edited_image": execution.image, "execution_result": execution, "safety_state": safety_state}

    def _enhancer_stage(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        enhanced = self.enhancer.enhance(state["edited_image"])
        self.logger.info("enhancer completed")
        self._log_step(state, "EnhancerStage", start, {})
        return {"enhanced_image": enhanced}

    def _discriminator_stage(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        report = self.discriminator.evaluate(state["enhanced_image"], state["prompt"], reference_image=state["loaded_image"])
        retry_count = state.get("retry_count", 0)

        self.logger.info(
            "discriminator score=%.3f accepted=%s",
            report.score,
            report.accepted,
        )
        self._log_step(
            state,
            "DiscriminatorStage",
            start,
            {"score": report.score, "accepted": report.accepted, "retry": retry_count},
        )

        safety_state = state.get("safety_state", PipelineGuardState())
        return {
            "quality_report": report.__dict__,
            "accepted": bool(report.accepted),
            "retry_count": retry_count,
            "safety_state": safety_state,
        }

    def _output_writer(self, state: PipelineState) -> PipelineState:
        os.makedirs(state["output_dir"], exist_ok=True)
        output_path = os.path.join(state["output_dir"], "edited_langgraph.png")
        save_image(state["enhanced_image"], output_path)

        if state.get("debug"):
            from image_editor_ai.debug.execution_report import ExecutionReportBuilder

            report_builder = ExecutionReportBuilder()
            if state.get("execution_result") is not None:
                execution_report = report_builder.build(
                    prompt=state["prompt"],
                    graph_spec=state["graph_spec"],
                    mask_tree=state["mask_tree"],
                    execution=state["execution_result"],
                    report=self.discriminator.evaluate(state["enhanced_image"], state["prompt"], reference_image=state["loaded_image"]),
                    skipped_nodes=[],
                    planner_metadata=getattr(state.get("graph_spec"), "metadata", {}),
                    safety=self.pipeline_guard.to_metadata(state.get("safety_state", PipelineGuardState())),
                )
                report_builder.save(execution_report, self.config.artifact_dir)
            self.visualizer.save_execution_log(
                state.get("execution_log", []),
                os.path.join(self.config.artifact_dir, "execution_log.json"),
            )

        return {"output_path": output_path}

    def _routing_after_discriminator(self, state: PipelineState) -> str:
        accepted = bool(state.get("accepted", False))
        retries = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", self.config.max_retries))

        if accepted:
            return "output"

        if retries + 1 >= max_retries:
            return "output"

        report = state.get("quality_report", {})
        graph_spec = state.get("graph_spec")
        if graph_spec is not None:
            transcript = self.transcript_extractor.generate(state["loaded_image"])
            planner_input = self._build_planner_input(
                image=state["loaded_image"],
                prompt=state["prompt"],
                transcript=transcript,
                available_labels=list(state.get("mask_tree", MaskTree()).nodes.keys()) if state.get("mask_tree") is not None else ["global"],
            )
            if hasattr(self.planner, "refine_plan"):
                state["graph_spec"] = self.planner.refine_plan(planner_input, graph_spec, report)
            else:
                state["graph_spec"] = self._adapt_graph_spec_for_retry(graph_spec, report)
        state["retry_count"] = retries + 1
        self.logger.warning("retrying node execution: attempt %d/%d", retries + 1, max_retries)
        return "retry"

    def _adapt_graph_spec_for_retry(self, graph_spec: Any, report: Any) -> Any:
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

    def _execute_tile_mode(self, graph_spec, image: np.ndarray, safety_state: PipelineGuardState):
        from image_editor_ai.core.node_graph import GraphExecutionResult

        tile_fn = lambda patch: self.executor.execute(
            graph_spec=graph_spec,
            image=patch,
            mask_tree=None,
            collect_intermediate=False,
        ).image
        merged = self.pipeline_guard.tile_processor.process(image, tile_fn)
        safety_state.fallback_actions.append("tile_processing_applied")
        return GraphExecutionResult(image=merged, intermediate={}, metrics={"tile_mode": 1.0})

    def _log_step(self, state: PipelineState, step: str, start_time: float, payload: dict[str, Any]) -> None:
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        entry = {
            "step": step,
            "duration_ms": round(duration_ms, 2),
            "payload": payload,
        }
        state.setdefault("execution_log", []).append(entry)

    def _save_segmentation_overlay(self, image: np.ndarray, mask_tree: MaskTree) -> None:
        os.makedirs(self.config.artifact_dir, exist_ok=True)
        overlay = image.copy()
        for label, node in mask_tree.nodes.items():
            if label == "root":
                continue
            color = self._label_color(label)
            mask = node.mask > 0
            overlay[mask] = ((0.6 * overlay[mask]) + (0.4 * color)).astype(np.uint8)
        save_image(overlay, os.path.join(self.config.artifact_dir, "segmentation_overlay.png"))

    def _save_node_outputs(self, intermediate: dict[str, np.ndarray]) -> None:
        node_dir = os.path.join(self.config.artifact_dir, "node_outputs")
        os.makedirs(node_dir, exist_ok=True)
        for name, img in intermediate.items():
            path = os.path.join(node_dir, f"{name}.png")
            save_image(img, path)
            if "denoise" in name:
                save_image(img, os.path.join(self.config.artifact_dir, "denoise_result.png"))

    def _label_color(self, label: str) -> np.ndarray:
        val = abs(hash(label)) % 255
        return np.array([val, (val * 2) % 255, (val * 3) % 255], dtype=np.uint8)

    def _build_planner_input(self, image: np.ndarray, prompt: str, transcript, available_labels: list[str]) -> PlannerInput:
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
