from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pydantic import BaseModel, ConfigDict, Field
from typing import Any, List

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec
from image_editor_ai.planner.schema_validation import EditGraphSchemaValidator
from image_editor_ai.planner.style_presets import detect_style_presets
from image_editor_ai.planner.vision_transcript import VisionTranscript
from image_editor_ai.utils.logger import get_logger


class PlannerInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    prompt: str
    transcript: VisionTranscript
    available_labels: List[str] = Field(default=None)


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

    def __init__(self, model_name: str = "Llama-3.2-1B-Instruct", use_llama_cpp: bool = False) -> None:
        self.model_name = model_name
        self.use_llama_cpp = use_llama_cpp
        self.schema_validator = EditGraphSchemaValidator()
        self.logger = get_logger("planner")
        self._llm = None

    def plan(self, planner_input: PlannerInput) -> GraphSpec:
        plan_json: dict[str, Any] | None = None

        if self.use_llama_cpp:
            plan_json = self._try_llama_cpp_plan_json(planner_input)
            if plan_json is not None:
                self.logger.info("planner llm draft created")

        if plan_json is None:
            plan_json = self._heuristic_plan_json(planner_input)
            self.logger.info("planner heuristic draft created")

        is_valid, err = self.schema_validator.validate(plan_json)
        if not is_valid:
            self.logger.warning("planner schema validation failed: %s", err)
            plan_json = self._heuristic_plan_json(planner_input)

        graph_spec = self.schema_validator.to_graph_spec(plan_json)
        graph_spec.metadata.update(
            {
                "planner": "local_llama_cpp" if self.use_llama_cpp else "local_llama_stub",
                "model_name": self.model_name,
                "prompt": planner_input.prompt,
                "transcript": json.dumps(planner_input.transcript.to_dict()),
            }
        )
        self.logger.info("planner graph generated with %d stages", len(graph_spec.stages))
        return graph_spec

    def _heuristic_plan_json(self, planner_input: PlannerInput) -> dict[str, Any]:
        prompt = planner_input.prompt.lower()
        transcript = planner_input.transcript
        quality_factor = float(getattr(transcript, "quality_factor", 0.85))
        prompt_strength = self._prompt_strength(prompt)
        presets = detect_style_presets(prompt)
        preset_params = self._combined_preset_params(presets)
        brightness_mean = float(getattr(transcript, "brightness_mean", 0.5))
        
        # 1. Global Edits (Always apply baseline correction)
        exposure_val = self._scale_strength(0.08, prompt_strength, quality_factor, -0.2, 0.2)
        if brightness_mean < 0.55:
            exposure_val += (0.55 - brightness_mean) * 0.8
            
        global_edits = [
            {"node_type": "denoise", "target": "global", "params": {"strength": self._scale_strength(0.12, prompt_strength, quality_factor, 0.03, 0.18)}},
            {"node_type": "exposure_adjust", "target": "global", "params": {"value": exposure_val}},
        ]
        
        # 2. Subject / Proactive Segment Edits
        segment_edits = []
        is_person = "person" in transcript.subject.lower()
        is_outdoor = "outdoor" in " ".join(transcript.background).lower()
        
        # Always treat faces/skin if person
        base_face_val = 0.15 if ("face" in prompt or "brighten" in prompt) else (0.55 - brightness_mean) * 0.6
        if is_person or base_face_val > 0.05:
             val = self._scale_strength(base_face_val if base_face_val > 0 else 0.1, prompt_strength, quality_factor, 0.0, 0.35)
             segment_edits.append({
                "segment_name": "subject_face",
                "edit_type": "color_scale",
                "nodes": [{"node_type": "face_brightness", "target": "subject_face", "params": {"value": val}}]
            })
            
        if is_person or "skin" in prompt or "smooth" in prompt:
            val = self._scale_strength(0.15 if "skin" in prompt else 0.08, prompt_strength, quality_factor, 0.02, 0.35)
            segment_edits.append({
                "segment_name": "subject_skin",
                "edit_type": "color_scale",
                "nodes": [{"node_type": "skin_smoothing", "target": "subject_skin", "params": {"strength": val}}]
            })
            
        if "shirt" in prompt or "t-shirt" in prompt or "vibrance" in prompt:
            val = self._scale_strength(0.08, prompt_strength, quality_factor, 0.0, 0.2)
            segment_edits.append({
                "segment_name": "tshirt",
                "edit_type": "color_scale",
                "nodes": [{"node_type": "vibrance", "target": "tshirt", "params": {"value": val}}]
            })

        # 3. Background Treatment
        diffusion_keywords = ["replace", "sunset", "generate", "look like", "make the sky", "remove", "inpaint"]
        if any(k in prompt for k in diffusion_keywords):
            target = "background" if any(k in prompt for k in ["sky", "background", "behind", "distant", "remove"]) else "subject"
            segment_edits.append({
                "segment_name": target,
                "edit_type": "diffusion",
                "nodes": [{
                    "node_type": "sdxl_inpaint",
                    "target": target,
                    "params": {
                        "prompt": prompt,
                        "strength": 0.85,
                        "steps": 25,
                        "guidance_scale": 7.5
                    }
                }]
            })
        elif is_outdoor or "portrait" in transcript.scene.lower() or "blur" in prompt:
            kernel = 21 if "blur" in prompt else 11
            segment_edits.append({
                "segment_name": "background",
                "edit_type": "color_scale",
                "nodes": [{"node_type": "background_blur", "target": "background", "params": {"kernel": kernel}}]
            })
            
        # [DRY RUN VALIDATION] Filter out hallucinated segment edits
        if planner_input.available_labels is not None:
            valid_labels = set(planner_input.available_labels)
            segment_edits = [se for se in segment_edits if se["segment_name"] in valid_labels]
            
        # 4. Final Touchups (Global Grade & Balance)
        final_touchups = []
        if "vintage" in prompt:
            color_base, color_max = 0.25, 0.45
        else:
            color_base, color_max = 0.12, 0.20
            
        c_strength = self._scale_strength(color_base, prompt_strength, quality_factor, 0.0, color_max)
        
        num_color_segments = sum(1 for e in segment_edits if e["edit_type"] == "color_scale")
        if num_color_segments >= 2:
            c_strength *= 0.65
            for ed in segment_edits:
                for nd in ed["nodes"]:
                    if nd["node_type"] in {"vibrance", "face_brightness"}:
                        nd["params"] = self._soften_params(nd["params"])
                        
        final_touchups.append({
            "node_type": "color_grade", "target": "global", "params": {
                "style": preset_params.get("style", "vintage" if "vintage" in prompt else "neutral"), 
                "strength": c_strength, 
                **preset_params
            }
        })
        
        val = self._scale_strength(0.08, prompt_strength, quality_factor, 0.0, 0.15)
        if num_color_segments >= 2: val *= 0.5
        final_touchups.append({"node_type": "vibrance", "target": "global", "params": {"value": val}})

        try:
            ctx = transcript.summary_text()
        except Exception:
            ctx = "Fallback heuristic context generation."

        return {
            "context_of_image": ctx,
            "global_edits": global_edits,
            "segment_edits": segment_edits,
            "final_touchups": final_touchups,
        }

    def refine_plan(self, planner_input: PlannerInput, graph_spec: GraphSpec, feedback: dict[str, Any]) -> GraphSpec:
        refined = GraphSpec(stages=[], metadata=dict(graph_spec.metadata))
        clip_pct = float(feedback.get("saturation_clip_pct", 0.0))
        color_stability = float(feedback.get("color_stability", 1.0))
        for stage in graph_spec.stages:
            new_ops: list[OperationSpec] = []
            for op in stage.operations:
                params = dict(op.parameters)
                if op.node in {"vibrance", "face_brightness", "exposure_adjust", "color_grade"}:
                    scale = 0.55 if clip_pct > 4.0 else 0.75
                    if "value" in params:
                        params["value"] = float(params["value"]) * scale
                    if "strength" in params:
                        params["strength"] = float(params["strength"]) * scale
                    if op.node == "color_grade" and color_stability < 0.7:
                        params["style"] = "neutral"
                new_ops.append(OperationSpec(node=op.node, target=op.target, parameters=params))
            refined.stages.append(GraphStage(mode=stage.mode, operations=new_ops))
        refined.metadata.update({"refined_from_feedback": True, "feedback": feedback})
        return refined

    def _combined_preset_params(self, presets: list[Any]) -> dict[str, Any]:
        if not presets:
            return {}
        merged: dict[str, Any] = {"style_preset": ",".join(p.name for p in presets)}
        contrast = sum(p.contrast for p in presets) / len(presets)
        saturation = sum(p.saturation for p in presets) / len(presets)
        grain = sum(p.grain for p in presets) / len(presets)
        warmth = sum(p.warmth for p in presets) / len(presets)
        vignette = sum(p.vignette for p in presets) / len(presets)
        color_shift = [sum(p.color_shift[i] for p in presets) / len(presets) for i in range(3)]
        return {**merged, "contrast": contrast, "saturation": saturation, "grain": grain, "warmth": warmth, "vignette": vignette, "color_shift": color_shift}

    def _prompt_strength(self, prompt: str) -> float:
        strong = {"strong", "dramatic", "highly", "very", "intense"}
        soft = {"subtle", "gentle", "light", "slight", "natural"}
        strength = 0.55
        if any(word in prompt for word in strong):
            strength += 0.2
        if any(word in prompt for word in soft):
            strength -= 0.15
        return float(max(0.35, min(strength, 1.0)))

    def _scale_strength(self, base: float, prompt_strength: float, quality_factor: float, lower: float, upper: float) -> float:
        scaled = base * prompt_strength * quality_factor
        return float(max(lower, min(scaled, upper)))

    def _soften_params(self, params: dict[str, Any]) -> dict[str, Any]:
        softened = dict(params)
        if "value" in softened:
            softened["value"] = float(softened["value"]) * 0.6
        if "strength" in softened:
            softened["strength"] = float(softened["strength"]) * 0.6
        return softened

    def _try_llama_cpp_plan_json(self, planner_input: PlannerInput) -> dict[str, Any] | None:
        try:
            if self._llm is None:
                from llama_cpp import Llama
                self._llm = Llama(model_path=self.model_name, n_ctx=4096, n_threads=4, verbose=False)
        except Exception as e:
            self.logger.warning("Failed to initialize Llama: %s", e)
            return None

        from image_editor_ai.planner.few_shot import retrieve_few_shot_context
        rag_context = retrieve_few_shot_context(planner_input.prompt)

        transcript_dict = planner_input.transcript.to_dict()
        sys_prompt = (
             "You are an elite, professional photo editor managing a complex retouching pipeline like Lightroom or Photoshop.\n"
             "Do not just blindly follow user prompts in isolation; automatically execute a complete professional workflow based on the image context.\n"
             "Analyze the VLM context. Always start with necessary global corrections, proactively target segments like subject faces/skin (even if not explicitly requested), separate or treat the background appropriately, and finish with a unifying color grade.\n"
             "Use generative diffusion for removing unwanted objects; use color_scale for realistic grading.\n"
             f"CRITICAL CONSTRAINT: You must ONLY target segments present in this available labels list: {planner_input.available_labels or ['global']}\n"
             f"{rag_context}"
        )
        user_prompt = {
            "prompt": planner_input.prompt,
            "transcript": transcript_dict,
        }
        
        tools = [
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

        try:
            raw = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps(user_prompt)},
                ],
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
        except Exception as e:
            self.logger.warning("Llama generation failed: %s", e)
            return None

        if not isinstance(data, dict):
            return None
        return data


