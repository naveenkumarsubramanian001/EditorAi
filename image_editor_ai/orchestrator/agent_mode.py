from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np

from image_editor_ai.orchestrator.langchain_tools import EditorToolset
from image_editor_ai.utils.logger import get_logger


@dataclass
class AgentModeConfig:
    enabled: bool = False
    model_name: str = "local-agent-llm"
    max_tool_calls: int = 8


class LangChainAgentExecutor:
    """LangChain-based dynamic tool orchestrator.

    The agent decides tool order from available capabilities. If LangChain or
    LLM backends are unavailable, execution falls back to deterministic routing.
    """

    def __init__(self, toolset: EditorToolset, config: AgentModeConfig | None = None) -> None:
        self.toolset = toolset
        self.config = config or AgentModeConfig()
        self.logger = get_logger("agent_mode")

    def run(self, image: np.ndarray, prompt: str) -> dict[str, Any]:
        context: dict[str, Any] = {
            "image": image,
            "prompt": prompt,
        }

        sequence = self._choose_tool_sequence(prompt)
        self.logger.info("agent selected tool sequence: %s", sequence)

        for idx, tool_name in enumerate(sequence[: self.config.max_tool_calls]):
            self.logger.info("agent invoking tool %d: %s", idx + 1, tool_name)
            self._invoke_tool(tool_name, context)

            if tool_name == "DiscriminatorTool":
                report = context.get("quality_report", {})
                if report.get("accepted", False):
                    break

        return {
            "final_image": context.get("enhanced_image", context.get("edited_image", image)),
            "quality_report": context.get("quality_report", {}),
            "tool_sequence": sequence,
        }

    def _choose_tool_sequence(self, prompt: str) -> list[str]:
        try:
            from langchain_core.output_parsers import JsonOutputParser
            from langchain_core.prompts import ChatPromptTemplate
        except Exception:
            return self._fallback_sequence()

        llm = self._build_llm()
        if llm is None:
            return self._fallback_sequence()

        parser = JsonOutputParser()
        schema_hint = {
            "tool_sequence": [
                "PlannerTool",
                "SegmentationTool",
                "NodeGraphExecutorTool",
                "EnhancerTool",
                "DiscriminatorTool",
            ]
        }

        prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an AI image-editing orchestrator. Return JSON only with key tool_sequence."
                    " Use tools from: PlannerTool, SegmentationTool, NodeGraphExecutorTool, EnhancerTool, DiscriminatorTool.",
                ),
                (
                    "user",
                    "Prompt: {user_prompt}. JSON schema example: {schema_hint}",
                ),
            ]
        )

        try:
            chain = prompt_template | llm | parser
            result = chain.invoke({"user_prompt": prompt, "schema_hint": json.dumps(schema_hint)})
            sequence = result.get("tool_sequence", []) if isinstance(result, dict) else []
            valid = [s for s in sequence if s in self._fallback_sequence()]
            if valid:
                if valid[-1] != "DiscriminatorTool":
                    valid.append("DiscriminatorTool")
                return valid
        except Exception:
            pass

        return self._fallback_sequence()

    def _build_llm(self) -> Any | None:
        # Prefer local llama.cpp backend for on-device orchestration.
        try:
            from langchain_community.chat_models import ChatLlamaCpp
        except Exception:
            return None

        try:
            return ChatLlamaCpp(
                model_path=self.config.model_name,
                temperature=0.0,
                n_ctx=2048,
                max_tokens=256,
                verbose=False,
            )
        except Exception:
            return None

    def _invoke_tool(self, tool_name: str, context: dict[str, Any]) -> None:
        if tool_name == "PlannerTool":
            out = self.toolset.planner_tool(image=context["image"], prompt=context["prompt"])
            context["edit_graph_spec"] = out["edit_graph_spec"]
            return

        if tool_name == "SegmentationTool":
            out = self.toolset.segmentation_tool(image=context["image"])
            context["mask_tree"] = out["mask_tree"]
            return

        if tool_name == "NodeGraphExecutorTool":
            if "mask_tree" not in context or "edit_graph_spec" not in context:
                return
            out = self.toolset.node_graph_executor_tool(
                image=context["image"],
                mask_tree=context["mask_tree"],
                edit_graph=context["edit_graph_spec"],
            )
            context["edited_image"] = out["edited_image"]
            return

        if tool_name == "EnhancerTool":
            source = context.get("edited_image", context["image"])
            out = self.toolset.enhancer_tool(image=source)
            context["enhanced_image"] = out["enhanced_image"]
            return

        if tool_name == "DiscriminatorTool":
            source = context.get("enhanced_image", context.get("edited_image", context["image"]))
            out = self.toolset.discriminator_tool(image=source, prompt=context["prompt"])
            context["quality_report"] = out["quality_report"]

    def _fallback_sequence(self) -> list[str]:
        return [
            "PlannerTool",
            "SegmentationTool",
            "NodeGraphExecutorTool",
            "EnhancerTool",
            "DiscriminatorTool",
        ]

    def route(self, user_prompt: str, available_tools: list[Any]) -> list[str]:
        # Placeholder deterministic routing; replace with real agent policy.
        _ = available_tools
        _ = user_prompt
        return [
            "PlannerTool",
            "SegmentationTool",
            "NodeGraphExecutorTool",
            "EnhancerTool",
            "DiscriminatorTool",
        ]
