from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pydantic import BaseModel, ConfigDict, Field
from typing import Any, List

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec
from image_editor_ai.perception.context_builder import StructuredImageContext
from image_editor_ai.perception.image_stats import ImageStats
from image_editor_ai.perception.visual_interrogation import VisualInterrogationResult
from image_editor_ai.planner.schema_validation import EditGraphSchemaValidator
from image_editor_ai.planner.style_presets import detect_style_presets
from image_editor_ai.planner.vision_transcript import VisionTranscript
from image_editor_ai.utils.logger import get_logger


class PlannerInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    prompt: str
    transcript: VisionTranscript
    structured_context: StructuredImageContext | None = None
    image_stats: ImageStats | None = None
    interrogation_result: VisualInterrogationResult | None = None
    available_labels: List[str] = Field(default=None)


class EditingStrategy(BaseModel):
    primary_subject: str = "global"
    image_quality_assessment: str = "unknown"
    recommended_edits: list[str] = Field(default_factory=list)
    risk_factors: list[str] = Field(default_factory=list)


class PlannerAgent(ABC):
    @abstractmethod
    def plan(self, planner_input: PlannerInput) -> GraphSpec:
        raise NotImplementedError

    def refine_plan(self, planner_input: PlannerInput, graph_spec: GraphSpec, feedback: dict[str, Any]) -> GraphSpec:
        return graph_spec


class LocalLlamaPlannerAgent(PlannerAgent):
    """Local LLaMA planner stub.

    Intended efficient local backends:
    - llama.cpp with TinyLlama/Llama-3.2-1B-Instruct GGUF
    - optional Ollama backend

    Current implementation uses lightweight rule heuristics and is ready to be
    replaced by an actual local model caller.
    """

    def __init__(self, model_name: str = "llama3.2", use_ollama: bool = False, use_llama_cpp: bool | None = None) -> None:
        self.model_name = model_name
        self.use_ollama = use_ollama
        # Backward compatibility: some callers still provide use_llama_cpp.
        if use_llama_cpp is True:
            self.use_ollama = False
        self.schema_validator = EditGraphSchemaValidator()
        self.logger = get_logger("planner")
        self._llm = None
        self.segment_priority = ["subject_face", "subject_skin", "subject_clothing", "subject", "background"]

    def plan(self, planner_input: PlannerInput) -> GraphSpec:
        strategy = self._try_llama_cpp_analysis_json(planner_input)
        if strategy is None:
            strategy = self._default_strategy(planner_input)

        plan_json = self._try_llama_cpp_plan_json(planner_input, strategy)
        if plan_json is None:
            raise ValueError("LLaMA Planner failed to generate a valid plan.")

        plan_json = self._apply_segment_priority_to_plan(plan_json, planner_input.available_labels)
            
        self.logger.info("planner llm draft created")

        is_valid, err = self.schema_validator.validate(plan_json)
        if not is_valid:
            raise ValueError(f"Planner schema validation failed: {err}")

        graph_spec = self.schema_validator.to_graph_spec(plan_json)
        graph_spec.metadata.update(
            {
                "planner": "local_llama_cpp",
                "model_name": self.model_name,
                "prompt": planner_input.prompt,
                "transcript": json.dumps(planner_input.transcript.to_dict()),
                "editing_strategy": strategy.model_dump(),
                "semantic_plan": plan_json,
                "structured_context": planner_input.structured_context.to_dict() if planner_input.structured_context is not None else None,
            }
        )
        self.logger.info("planner graph generated with %d stages", len(graph_spec.stages))
        return graph_spec

    def refine_plan(self, planner_input: PlannerInput, graph_spec: GraphSpec, feedback: dict[str, Any]) -> GraphSpec:
        semantic_plan = graph_spec.metadata.get("semantic_plan") if isinstance(graph_spec.metadata, dict) else None
        if not isinstance(semantic_plan, dict):
            semantic_plan = self.schema_validator.from_graph_spec(graph_spec)

        refined_json = self._try_llama_cpp_refine_json(planner_input, semantic_plan, feedback)
        if refined_json is None:
            self.logger.warning("Agentic refine failed. Returning original graph.")
            return graph_spec

        refined_json = self._apply_segment_priority_to_plan(refined_json, planner_input.available_labels)
            
        is_valid, err = self.schema_validator.validate(refined_json)
        if not is_valid:
            self.logger.warning("Agentic refine invalid schema: %s. Returning original graph.", err)
            return graph_spec
            
        new_spec = self.schema_validator.to_graph_spec(refined_json)
        new_spec.metadata.update(
            {
                "refined_from_feedback": True,
                "feedback": feedback,
                "planner": "local_llama_cpp",
                "semantic_plan": refined_json,
                "structured_context": planner_input.structured_context.to_dict() if planner_input.structured_context is not None else None,
                "interrogation_result": planner_input.interrogation_result.to_dict() if planner_input.interrogation_result is not None else None,
            }
        )
        return new_spec

    def _get_tools_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "submit_plan",
                    "description": "Submit the finalized Advanced Editing Plan.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "context_of_image": {"type": "string"},
                            "global_edits": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "node_type": {"type": "string"},
                                        "target": {"type": "string"},
                                        "params": {"type": "object"}
                                    }
                                }
                            },
                            "segment_edits": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "segment_name": {"type": "string"},
                                        "edit_type": {"type": "string", "enum": ["color_scale", "diffusion"]},
                                        "nodes": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "node_type": {"type": "string"},
                                                    "target": {"type": "string"},
                                                    "params": {"type": "object"}
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                            "final_touchups": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "node_type": {"type": "string"},
                                        "target": {"type": "string"},
                                        "params": {"type": "object"}
                                    }
                                }
                            }
                        },
                        "required": ["context_of_image", "global_edits", "segment_edits", "final_touchups"]
                    }
                }
            }
        ]

    def _execute_llm_with_retries(self, messages: list[dict[str, str]], max_retries: int = 3) -> dict[str, Any] | None:
        tools = self._get_tools_schema()
        
        for attempt in range(max_retries):
            try:
                if getattr(self, "use_ollama", False):
                    import urllib.request
                    
                    payload = {
                        "model": self.model_name,
                        "messages": messages,
                        "tools": tools,
                        "temperature": 0.1,
                        "max_tokens": 1024
                    }
                    req = urllib.request.Request(
                        "http://localhost:11434/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"}
                    )
                    with urllib.request.urlopen(req) as response:
                        raw = json.loads(response.read().decode('utf-8'))
                else:
                    raw = self._llm.create_chat_completion(
                        messages=messages,
                        tools=tools,
                        tool_choice={"type": "function", "function": {"name": "submit_plan"}},
                        temperature=0.1,
                        max_tokens=1024,
                    )
                choice = raw["choices"][0]["message"]
                
                if "tool_calls" in choice and choice["tool_calls"]:
                    func_args = choice["tool_calls"][0]["function"]["arguments"]
                    data = json.loads(func_args.strip())
                else:
                    data = json.loads(choice["content"].strip())
                    
                is_valid, validation_err = self.schema_validator.validate(data)
                if not is_valid:
                    raise ValueError(f"Schema Validation Error: {validation_err}")
                    
                return data
                
            except Exception as e:
                self.logger.warning("LLM JSON hallucination or validation crash (Attempt %d): %s", attempt+1, e)
                messages.append({"role": "assistant", "content": json.dumps(data) if 'data' in locals() else "INVALID OUTPUT"})
                messages.append({"role": "user", "content": f"Your previous output failed with this error: '{str(e)}'. Please critically review the required robust schema structure. Output ONLY raw verified JSON. Example: do not forget to define 'params' for the nodes."})
                
        self.logger.error("LLM exhausted all 3 formatting retry attempts.")
        return None

    def _execute_llm_json(self, messages: list[dict[str, str]], max_retries: int = 2) -> dict[str, Any] | None:
        for _ in range(max_retries):
            try:
                if getattr(self, "use_ollama", False):
                    import urllib.request

                    payload = {
                        "model": self.model_name,
                        "messages": messages,
                        "temperature": 0.1,
                        "max_tokens": 768,
                    }
                    req = urllib.request.Request(
                        "http://localhost:11434/v1/chat/completions",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req) as response:
                        raw = json.loads(response.read().decode("utf-8"))
                else:
                    raw = self._llm.create_chat_completion(
                        messages=messages,
                        temperature=0.1,
                        max_tokens=768,
                    )

                content = raw["choices"][0]["message"].get("content", "{}")
                return json.loads(content.strip())
            except Exception:
                continue
        return None

    def _try_llama_cpp_analysis_json(self, planner_input: PlannerInput) -> EditingStrategy | None:
        try:
            if not getattr(self, "use_ollama", False) and self._llm is None:
                from llama_cpp import Llama

                self._llm = Llama(model_path=self.model_name, n_ctx=4096, n_threads=4, verbose=False)
        except Exception as e:
            self.logger.warning("Failed to initialize Llama for analysis stage: %s", e)
            return None

        context_block = self._build_context_block(planner_input)
        sys_prompt = (
            "You are an image editing strategy analyst. Produce only JSON with keys: "
            "primary_subject, image_quality_assessment, recommended_edits, risk_factors. "
            "recommended_edits and risk_factors must be arrays of short strings."
        )
        user_prompt = {
            "prompt": planner_input.prompt,
            "context": context_block,
        }
        payload = self._execute_llm_json(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
            max_retries=2,
        )
        if payload is None:
            return None
        try:
            return EditingStrategy.model_validate(payload)
        except Exception:
            return None

    def _try_llama_cpp_plan_json(self, planner_input: PlannerInput, strategy: EditingStrategy) -> dict[str, Any] | None:
        try:
            if not getattr(self, "use_ollama", False) and self._llm is None:
                from llama_cpp import Llama
                self._llm = Llama(model_path=self.model_name, n_ctx=4096, n_threads=4, verbose=False)
        except Exception as e:
            self.logger.warning("Failed to initialize Llama: %s", e)
            return None

        from image_editor_ai.planner.few_shot import retrieve_few_shot_context
        rag_context = retrieve_few_shot_context(planner_input.prompt)

        transcript_dict = planner_input.transcript.to_dict()
        context_block = self._build_context_block(planner_input)
        sys_prompt = (
            "You are an elite professional photo editor orchestrating a modular AI image-editing pipeline comparable to Lightroom, Photoshop, or professional studio retouching tools.\n\n"

            "Your job is not to blindly follow user prompts. Instead, interpret the user request and automatically design a complete, professional editing workflow that improves the image while preserving realism.\n\n"

            "EDITORIAL PRINCIPLES:\n"
            "- Always prioritize natural and high-quality results.\n"
            "- Avoid over-processing, artifacts, or unrealistic colors.\n"
            "- Edits should be subtle and cumulative rather than extreme.\n"
            "- Respect the structure of the scene and maintain consistency across subjects and background.\n\n"

            "PIPELINE WORKFLOW:\n"
            "When generating the editing plan, follow this professional sequence whenever appropriate:\n"
            "1. Global corrections (exposure, white balance, noise reduction, tone).\n"
            "2. Subject-aware corrections (faces, skin, clothing, main objects).\n"
            "3. Background adjustments (blur, color balance, atmosphere).\n"
            "4. Style or creative grading (cinematic, vintage, etc.).\n"
            "5. Final polish (grain, sharpening, resolution enhancement).\n\n"

            "SEGMENTATION-AWARE EDITING:\n"
            "You must respect the available segmentation labels provided by the system.\n"
            "You are only allowed to target segments that exist in the available label list.\n"
            "If a requested region does not exist, gracefully fall back to a reasonable alternative (usually 'global').\n\n"

            f"AVAILABLE SEGMENT LABELS: {planner_input.available_labels or ['global']}\n\n"

            "NODE USAGE GUIDELINES:\n"
            "- Use generative diffusion nodes when removing objects, replacing textures, or performing structural edits.\n"
            "- Use classical adjustment nodes (exposure, vibrance, color_scale, blur) for photometric corrections.\n"
            "- Use 'color_scale' for realistic color grading and tonal adjustments.\n"
            "- Use 'real_esrgan' only as a final enhancement step when the prompt indicates high quality, 4K, upscaling, restoration, or enhancement.\n\n"

            "SEGMENT PRIORITY GUIDELINES:\n"
            "If subjects are present, prioritize editing in this order:\n"
            "1. subject_face\n"
            "2. subject_skin\n"
            "3. subject_clothing\n"
            "4. main_subject\n"
            "5. background\n"
            "If these labels are unavailable, default to 'global'.\n\n"

            "OBJECT REMOVAL RULES:\n"
            "For removing unwanted objects or distracting elements, use diffusion-based inpainting nodes with correct masks.\n"
            "Never perform destructive global edits when a targeted mask is available.\n\n"

            "SAFETY RULES:\n"
            "- Never target a label that does not exist in the available label list.\n"
            "- Never assume segmentation exists unless explicitly listed.\n"
            "- Avoid stacking multiple extreme adjustments that could cause artifacts.\n\n"

            "IMAGE CONTEXT:\n"
            f"{context_block}\n\n"

            "PLANNER MUST USE THE EDITING STRATEGY OUTPUT FROM STAGE 1.\n"

            "Finally, output a coherent editing plan that follows a professional retouching workflow.\n\n"

            f"{rag_context}"
        )
        user_prompt = {
            "prompt": planner_input.prompt,
            "transcript": transcript_dict,
            "editing_strategy": strategy.model_dump(),
            "structured_context": planner_input.structured_context.to_dict() if planner_input.structured_context is not None else None,
            "image_stats": {
                "brightness_mean": planner_input.image_stats.brightness_mean,
                "contrast": planner_input.image_stats.contrast,
                "saturation": planner_input.image_stats.saturation,
                "noise_level": planner_input.image_stats.noise_level,
                "sharpness": planner_input.image_stats.sharpness,
                "dynamic_range": planner_input.image_stats.dynamic_range,
            }
            if planner_input.image_stats is not None
            else None,
        }
        
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(user_prompt)},
        ]
        
        return self._execute_llm_with_retries(messages)

    def _try_llama_cpp_refine_json(
        self,
        planner_input: PlannerInput,
        semantic_plan: dict[str, Any],
        feedback: dict[str, Any],
    ) -> dict[str, Any] | None:
        # Recursive visual feedback reasoning
        context_block = self._build_context_block(planner_input)
        sys_prompt = (
            "You are an elite professional photo editor supervising an automated image-editing pipeline.\n\n"

            "You have just completed a rendering pass of your previously generated editing graph, and the result FAILED the Quality Control Discriminator.\n"
            "Your task is to carefully analyze the feedback metrics and the new vision transcript of the rendered image, then revise the editing graph to correct the problems.\n\n"

            "IMPORTANT: You are performing a refinement step, NOT a full redesign of the edit.\n"
            "You should modify the previous graph conservatively by reducing or adjusting problematic operations rather than inventing completely new edits.\n\n"

            "QUALITY CORRECTION STRATEGY:\n"
            "- If saturation clipping is high → reduce vibrance, saturation, or color-scale intensity.\n"
            "- If color stability is poor → simplify the color grading or revert to neutral tones.\n"
            "- If brightness artifacts appear → reduce exposure or highlight adjustments.\n"
            "- If the discriminator reports visual artifacts → remove or weaken the node most likely responsible.\n"
            "- Prefer halving the strength/value of problematic nodes rather than deleting the entire workflow.\n\n"

            "EDITING PRINCIPLES:\n"
            "- Maintain natural, realistic image appearance.\n"
            "- Avoid overprocessing.\n"
            "- Preserve successful parts of the previous graph whenever possible.\n"
            "- Apply minimal changes needed to satisfy the quality constraints.\n\n"

            "SEGMENTATION CONSTRAINT:\n"
            "You MUST only target segments that exist in the provided available labels list.\n"
            "If a requested segment is not present, fall back to 'global'.\n"
            "Never invent new labels.\n\n"

            f"AVAILABLE SEGMENT LABELS: {planner_input.available_labels or ['global']}\n\n"

            "OUTPUT REQUIREMENTS:\n"
            "- Output a corrected JSON node graph that follows the same schema as the previous graph.\n"
            "- Keep the structure consistent when possible.\n"
            "- Only modify nodes necessary to resolve the quality failures.\n\n"

            "Use updated structured image context and interrogation findings to identify which node likely caused the failure.\n\n"

            "UPDATED IMAGE CONTEXT:\n"
            f"{context_block}\n\n"

            "Your goal is to produce a stable, artifact-free edit that passes the discriminator while remaining faithful to the original prompt."
        )

        user_prompt = {
            "original_prompt": planner_input.prompt,
            "newly_rendered_vlm_transcript": planner_input.transcript.to_dict(),
            "structured_context": planner_input.structured_context.to_dict() if planner_input.structured_context is not None else None,
            "interrogation_result": planner_input.interrogation_result.to_dict() if planner_input.interrogation_result is not None else None,
            "previous_graph_that_failed": semantic_plan,
            "quality_feedback_report": {
                "score": feedback.get("score"),
                "saturation_clipping_percentage": feedback.get("saturation_clip_pct"),
                "color_stability": feedback.get("color_stability"),
                "notes": feedback.get("notes")
            }
        }
        
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(user_prompt)},
        ]
        
        return self._execute_llm_with_retries(messages)

    def _default_strategy(self, planner_input: PlannerInput) -> EditingStrategy:
        primary_subject = "global"
        labels = planner_input.available_labels or []
        for label in self.segment_priority:
            if label in labels:
                primary_subject = label
                break

        quality = "balanced"
        risks: list[str] = []
        recs: list[str] = ["global_tone_balance", "subject_focused_adjustments"]
        if planner_input.image_stats is not None:
            st = planner_input.image_stats
            if st.noise_level > 0.35:
                recs.append("denoise")
                risks.append("noise_amplification")
            if st.sharpness < 0.2:
                recs.append("deblur")
                quality = "soft_or_blurry"
            if st.dynamic_range < 0.25:
                recs.append("dynamic_range_limited")

        return EditingStrategy(
            primary_subject=primary_subject,
            image_quality_assessment=quality,
            recommended_edits=recs,
            risk_factors=risks,
        )

    def _build_context_block(self, planner_input: PlannerInput) -> str:
        lines = [
            "Image Context:",
            f"Scene Summary: {planner_input.transcript.summary_text()}",
        ]
        if planner_input.structured_context is not None:
            ctx = planner_input.structured_context
            lines.extend(
                [
                    f"Lighting: {ctx.lighting}",
                    f"Noise level: {ctx.noise_level}",
                    f"Background complexity: {ctx.background_complexity}",
                    f"Subjects detected: {ctx.subject_count}",
                    f"Dominant objects: {', '.join(ctx.dominant_objects) if ctx.dominant_objects else 'unknown'}",
                ]
            )
        if planner_input.image_stats is not None:
            st = planner_input.image_stats
            lines.extend(
                [
                    "Image Stats:",
                    f"Brightness: {st.brightness_mean:.3f}",
                    f"Contrast: {st.contrast:.3f}",
                    f"Saturation: {st.saturation:.3f}",
                    f"Noise estimate: {st.noise_level:.3f}",
                    f"Sharpness estimate: {st.sharpness:.3f}",
                    f"Dynamic range: {st.dynamic_range:.3f}",
                ]
            )
        lines.append(f"Available labels: {planner_input.available_labels or ['global']}")
        return "\n".join(lines)

    def _apply_segment_priority_to_plan(self, plan_json: dict[str, Any], available_labels: list[str] | None) -> dict[str, Any]:
        labels = set(available_labels or [])
        segment_edits = plan_json.get("segment_edits", [])
        if not isinstance(segment_edits, list):
            return plan_json

        alias = {
            "primary_subject": "subject",
            "main_subject": "subject",
            "subject_clothing": "clothes",
        }

        def fallback_segment() -> str:
            for key in self.segment_priority:
                if key in labels:
                    return key
                mapped = alias.get(key)
                if mapped is not None and mapped in labels:
                    return mapped
            return "global"

        resolved: list[dict[str, Any]] = []
        for seg in segment_edits:
            if not isinstance(seg, dict):
                continue
            name = str(seg.get("segment_name", "global"))
            normalized = alias.get(name, name)
            if labels and normalized not in labels:
                normalized = fallback_segment()

            nodes = seg.get("nodes", [])
            if isinstance(nodes, list):
                for node in nodes:
                    if isinstance(node, dict):
                        node["target"] = normalized

            seg["segment_name"] = normalized
            resolved.append(seg)

        priority_index = {name: idx for idx, name in enumerate(self.segment_priority)}
        resolved.sort(key=lambda s: priority_index.get(str(s.get("segment_name", "global")), 999))
        plan_json["segment_edits"] = resolved
        return plan_json

