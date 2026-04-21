from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from image_editor_ai.core.node_graph import NodeGraphExecutor
from image_editor_ai.discriminator.style_discriminator import StyleDiscriminator
from image_editor_ai.enhancer.real_esrgan_enhancer import BaseEnhancer
from image_editor_ai.perception.context_builder import StructuredContextBuilder
from image_editor_ai.perception.image_stats import ImageStatsExtractor
from image_editor_ai.perception.scene_graph import SceneGraphBuilder
from image_editor_ai.perception.visual_interrogation import VisualInterrogationAgent
from image_editor_ai.planner.planner import PlannerAgent, PlannerInput
from image_editor_ai.planner.schema_validation import EditGraphSchemaValidator
from image_editor_ai.planner.vision_transcript import VisionTranscriptExtractor
from image_editor_ai.segmentation.mask_classifier import MaskClassifier
from image_editor_ai.segmentation.mask_tree import MaskNode, MaskTree
from image_editor_ai.segmentation.sam_wrapper import SamModelWrapper
from image_editor_ai.segmentation.tree_builder import SegmentationTreeBuilder


class PlannerToolInput(BaseModel):
    image: Any = Field(description="RGB image array")
    prompt: str


class PlannerToolOutput(BaseModel):
    edit_graph_spec: dict[str, Any]


class SegmentationToolInput(BaseModel):
    image: Any = Field(description="RGB image array")


class SegmentationToolOutput(BaseModel):
    mask_tree: dict[str, Any]


class NodeGraphExecutorToolInput(BaseModel):
    image: Any = Field(description="RGB image array")
    mask_tree: Any
    edit_graph: dict[str, Any]


class NodeGraphExecutorToolOutput(BaseModel):
    edited_image: Any
    intermediate_count: int


class EnhancerToolInput(BaseModel):
    image: Any = Field(description="RGB image array")


class EnhancerToolOutput(BaseModel):
    enhanced_image: Any


class DiscriminatorToolInput(BaseModel):
    image: Any = Field(description="RGB image array")
    prompt: str


class DiscriminatorToolOutput(BaseModel):
    quality_report: dict[str, Any]


@dataclass
class ToolRuntime:
    planner: PlannerAgent
    transcript_extractor: VisionTranscriptExtractor
    sam_wrapper: SamModelWrapper
    classifier: MaskClassifier
    tree_builder: SegmentationTreeBuilder
    node_executor: NodeGraphExecutor
    enhancer: BaseEnhancer
    discriminator: StyleDiscriminator
    schema_validator: EditGraphSchemaValidator


class EditorToolset:
    """Structured tool wrapper around existing pipeline components."""

    def __init__(self, runtime: ToolRuntime) -> None:
        self.runtime = runtime
        self.image_stats_extractor = ImageStatsExtractor()
        self.visual_interrogation = VisualInterrogationAgent(max_questions=6)
        self.context_builder = StructuredContextBuilder()
        self.scene_graph_builder = SceneGraphBuilder()

    def planner_tool(self, image: np.ndarray, prompt: str) -> dict[str, Any]:
        transcript = self.runtime.transcript_extractor.generate(image)
        image_stats = self.image_stats_extractor.extract(image)
        interrogation = self.visual_interrogation.interrogate(
            image=image,
            prompt=prompt,
            transcript_summary=transcript.summary_text(),
            image_stats=image_stats,
        )
        available_labels = ["global"]
        scene_graph = self.scene_graph_builder.build(transcript.summary_text(), available_labels)
        structured_context = self.context_builder.build(
            transcript_summary=transcript.summary_text(),
            interrogation=interrogation,
            image_stats=image_stats,
            available_labels=available_labels,
            scene_graph=scene_graph,
        )
        graph_spec = self.runtime.planner.plan(
            PlannerInput(
                prompt=prompt,
                transcript=transcript,
                structured_context=structured_context,
                image_stats=image_stats,
                interrogation_result=interrogation,
                available_labels=available_labels,
            )
        )
        payload = self.runtime.schema_validator.from_graph_spec(graph_spec)
        return PlannerToolOutput(edit_graph_spec=payload).model_dump()

    def segmentation_tool(self, image: np.ndarray) -> dict[str, Any]:
        candidates = self.runtime.sam_wrapper.segment(image)
        labeled = self.runtime.classifier.classify(candidates=candidates, image=image)
        tree = self.runtime.tree_builder.build(labeled, image=image)
        return SegmentationToolOutput(mask_tree=self._serialize_mask_tree(tree)).model_dump()

    def node_graph_executor_tool(self, image: np.ndarray, mask_tree: MaskTree | dict[str, Any], edit_graph: dict[str, Any]) -> dict[str, Any]:
        tree_obj = self._deserialize_mask_tree(mask_tree) if isinstance(mask_tree, dict) else mask_tree
        graph_spec = self.runtime.schema_validator.to_graph_spec(edit_graph)
        execution = self.runtime.node_executor.execute(
            graph_spec=graph_spec,
            image=image,
            mask_tree=tree_obj,
            collect_intermediate=True,
        )
        return NodeGraphExecutorToolOutput(
            edited_image=execution.image,
            intermediate_count=len(execution.intermediate),
        ).model_dump()

    def enhancer_tool(self, image: np.ndarray) -> dict[str, Any]:
        enhanced = self.runtime.enhancer.enhance(image)
        return EnhancerToolOutput(enhanced_image=enhanced).model_dump()

    def discriminator_tool(self, image: np.ndarray, prompt: str) -> dict[str, Any]:
        report = self.runtime.discriminator.evaluate(image, prompt)
        return DiscriminatorToolOutput(quality_report=report.__dict__).model_dump()

    def build_langchain_tools(self) -> list[Any]:
        """Return LangChain StructuredTool objects if LangChain is installed."""

        try:
            from langchain_core.tools import StructuredTool
        except Exception as exc:
            raise RuntimeError(
                "LangChain is not installed. Install langchain-core to use tool mode."
            ) from exc

        return [
            StructuredTool.from_function(
                name="PlannerTool",
                func=lambda image, prompt: self.planner_tool(image=image, prompt=prompt),
                description="Generate validated edit graph from prompt and image.",
                args_schema=PlannerToolInput,
            ),
            StructuredTool.from_function(
                name="SegmentationTool",
                func=lambda image: self.segmentation_tool(image=image),
                description="Generate hierarchical mask tree from input image.",
                args_schema=SegmentationToolInput,
            ),
            StructuredTool.from_function(
                name="NodeGraphExecutorTool",
                func=lambda image, mask_tree, edit_graph: self.node_graph_executor_tool(
                    image=image,
                    mask_tree=mask_tree,
                    edit_graph=edit_graph,
                ),
                description="Execute image node graph on segmented targets.",
                args_schema=NodeGraphExecutorToolInput,
            ),
            StructuredTool.from_function(
                name="EnhancerTool",
                func=lambda image: self.enhancer_tool(image=image),
                description="Apply final enhancement or upscaling stage.",
                args_schema=EnhancerToolInput,
            ),
            StructuredTool.from_function(
                name="DiscriminatorTool",
                func=lambda image, prompt: self.discriminator_tool(image=image, prompt=prompt),
                description="Score output quality against prompt and artifact checks.",
                args_schema=DiscriminatorToolInput,
            ),
        ]

    def _deserialize_mask_tree(self, payload: dict[str, Any]) -> MaskTree:
        tree = MaskTree()
        nodes = payload.get("nodes", {})

        for label, node_info in nodes.items():
            bbox = tuple(node_info.get("bbox", (0, 0, 0, 0)))
            raw_mask = node_info.get("mask")
            if raw_mask is None:
                mask = np.zeros((1, 1), dtype=np.uint8)
            else:
                mask = np.array(raw_mask, dtype=np.uint8)
            tree.add_node(
                MaskNode(
                    label=label,
                    mask=mask,
                    bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
                    parent=node_info.get("parent"),
                    confidence=float(node_info.get("confidence", 1.0)),
                )
            )

        root = payload.get("root")
        if root and root in tree.nodes:
            tree.root_label = root

        return tree

    def _serialize_mask_tree(self, tree: MaskTree) -> dict[str, Any]:
        data = {"root": tree.root_label, "nodes": {}}
        for label, node in tree.nodes.items():
            data["nodes"][label] = {
                "parent": node.parent,
                "children": node.children,
                "bbox": list(node.bbox),
                "mask": node.mask.tolist(),
            }
        return data
