from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Dict, List, Any

import numpy as np

from image_editor_ai.utils.image_metrics import compute_image_metrics


class VisionTranscript(BaseModel):
    scene: str
    subject: str
    attributes: List[str]
    background: List[str]
    quality_factor: float = Field(default=1.0)
    brightness_mean: float = Field(default=0.5)
    saturation_mean: float = Field(default=64.0)
    vlm_narration: str = Field(default="")

    def summary_text(self) -> str:
        if self.vlm_narration:
            base = f"VLM Details: {self.vlm_narration}"
        else:
            attrs = ", ".join(self.attributes)
            bg = ", ".join(self.background)
            base = f"This is a {self.scene} focusing on {self.subject}. It features {attrs} in a {bg} setting."
            
        return (f"{base} "
                f"The image quality factor is {self.quality_factor:.2f}, "
                f"with a brightness mean of {self.brightness_mean:.2f} "
                f"and saturation mean of {self.saturation_mean:.2f}.")
                
    def to_dict(self) -> Dict[str, Any]:
        data = self.model_dump()
        data["summary_text"] = self.summary_text()
        return data


class VisionTranscriptExtractor:
    """Vision-language transcript using zero-shot CLIP Vision Transformer classification."""

    def __init__(self, model_registry=None, use_ollama_vlm: bool = True, ollama_model_name: str = "llama3.2-vision:latest", ollama_llm_name: str = "llama3.1:latest"):
        self.registry = model_registry
        self.use_ollama_vlm = use_ollama_vlm
        self.ollama_model_name = ollama_model_name
        self.ollama_llm_name = ollama_llm_name

    def generate(self, image: np.ndarray, user_prompt: str = None) -> VisionTranscript:
        h, w = image.shape[:2]
        metrics = compute_image_metrics(image)
        quality_factor = float(np.clip(1.05 - abs(metrics.brightness_mean - 0.5) * 0.7 - metrics.saturation_mean / 500.0, 0.55, 1.0))
        
        # Default fallbacks
        orientation = "portrait" if h >= w else "landscape"
        scene = f"{orientation} photo"
        subject = "person"
        attributes = ["natural lighting"]
        background = ["outdoor"]

        try:
            if self.registry is None:
                from image_editor_ai.models.model_registry import get_model_registry
                self.registry = get_model_registry()
                
            import torch
            import cv2
            import base64
            import json
            import urllib.request
            
            # Downsample for faster VLM processing
            max_dim = 1024
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                preview = cv2.resize(image, (int(w * scale), int(h * scale)))
            else:
                preview = image

            # --- Primary: Try Ollama VLM (Replacing Moondream) ---
            if self.use_ollama_vlm:
                # Convert the OpenCV frame direct into a Base64 encoded JPEG 
                _, buffer = cv2.imencode('.jpg', cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
                b64_image = base64.b64encode(buffer).decode('utf-8')
                
                # Phase 1: Base Context Scan
                print("Running Phase 1 VLM Initial Scan...")
                base_q = "Describe the photo comprehensively. Mention the subject, background layout, and the lighting quality."
                payload = {"model": self.ollama_model_name, "messages": [{"role": "user", "content": base_q, "images": [b64_image]}], "stream": False, "temperature": 0.1}
                req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as response:
                    base_summary = json.loads(response.read().decode('utf-8'))["message"]["content"]
                    
                vlm_summary = base_summary
                
                # Phase 2: Chain of Thought Interrogation Loop
                if user_prompt:
                    print("Running Phase 2 LLM Logic Interrogation...")
                    interrogation_q = (
                        f"You are a professional image editing logic agent. The user wants to: '{user_prompt}'.\n"
                        f"Here is a generic visual summary of the source image: '{base_summary}'\n\n"
                        f"What SPECIFIC visual details do you need to know about the image to achieve the user's intent flawlessly? Generate exactly 3 tight, highly targeted visual questions for a vision model to answer. DO NOT output any other text."
                    )
                    llm_payload = {"model": self.ollama_llm_name, "messages": [{"role": "user", "content": interrogation_q}], "stream": False, "temperature": 0.1}
                    req_2 = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(llm_payload).encode("utf-8"), headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req_2, timeout=180) as response_2:
                        targeted_questions = json.loads(response_2.read().decode('utf-8'))["message"]["content"]
                        
                    print(f"  -> Generated Probing Questions: \n{targeted_questions}\n")
                    print("Running Phase 3 High-Fidelity VLM Scan...")
                    # Phase 3: Final VLM Deep Context extraction
                    final_q = f"Look at the image carefully. Please answer the following questions strictly based on what is in the image:\n{targeted_questions}"
                    payload_3 = {"model": self.ollama_model_name, "messages": [{"role": "user", "content": final_q, "images": [b64_image]}], "stream": False, "temperature": 0.1}
                    req_3 = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(payload_3).encode("utf-8"), headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req_3, timeout=180) as response_3:
                        deep_context = json.loads(response_3.read().decode('utf-8'))["message"]["content"]
                        
                    vlm_summary = f"Base Context: {base_summary}\n\nDeep Edited Specific Context: {deep_context}"
                
                return VisionTranscript(
                    scene=scene, subject=subject, attributes=attributes, background=background,
                    quality_factor=quality_factor, brightness_mean=metrics.brightness_mean, saturation_mean=metrics.saturation_mean,
                    vlm_narration=vlm_summary
                )
            else:
                # Legacy Moondream execution stub (to keep original HF registry logic pure if toggle is flipped)
                from PIL import Image
                pil_image = Image.fromarray(preview.astype(np.uint8))
                vlm_model, vlm_tokenizer = getattr(self.registry, "get_vlm", lambda: (None, None))()
                if vlm_model is not None and vlm_tokenizer is not None:
                    enc_image = vlm_model.encode_image(pil_image)
                    question = "Describe the photo comprehensively. Mention the subject, background layout, and the lighting quality."
                    vlm_summary = vlm_model.answer_question(enc_image, question, vlm_tokenizer)
                    
                    return VisionTranscript(
                        scene=scene, subject=subject, attributes=attributes, background=background,
                        quality_factor=quality_factor, brightness_mean=metrics.brightness_mean, saturation_mean=metrics.saturation_mean,
                        vlm_narration=vlm_summary
                    )

            # --- Fallback: Zero-Shot CLIP ---
            clip_model, clip_processor = self.registry.get_clip()
            
            prompts_scene = ["a portrait photo", "a landscape photo", "a macro shot", "an indoor scene", "a selfie"]
            prompts_subject = ["a person", "an animal", "a vehicle", "food", "a building", "an object", "nature"]
            prompts_attr = ["natural lighting", "artificial lighting", "high contrast", "soft lighting", "colorful"]
            prompts_bg = ["an outdoor background", "an indoor background", "a studio backdrop", "a city background", "a nature background"]
            
            all_texts = prompts_scene + prompts_subject + prompts_attr + prompts_bg
            
            inputs = clip_processor(text=all_texts, images=pil_image, return_tensors="pt", padding=True)
            inputs = {k: v.to(clip_model.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = clip_model(**inputs)
            # single image logits
            logits = outputs.logits_per_image[0].cpu().numpy()
            
            def get_best(texts: list[str], start_idx: int) -> tuple[str, int]:
                end_idx = start_idx + len(texts)
                sub_logits = logits[start_idx:end_idx]
                best_idx = int(np.argmax(sub_logits))
                best = texts[best_idx]
                return best.replace("an ", "").replace("a ", "").replace(" background", ""), end_idx
                
            idx = 0
            scene, idx = get_best(prompts_scene, idx)
            subject, idx = get_best(prompts_subject, idx)
            attr, idx = get_best(prompts_attr, idx)
            bg, idx = get_best(prompts_bg, idx)
            
            attributes = [attr]
            background = [bg]
        except Exception as e:
            print(f"VLM Extraction Exception: {e}")
            # Fallback gracefully if CLIP is missing/fails or dev_mode disables model loading
            pass

        return VisionTranscript(
            scene=scene,
            subject=subject,
            attributes=attributes,
            background=background,
            quality_factor=quality_factor,
            brightness_mean=metrics.brightness_mean,
            saturation_mean=metrics.saturation_mean,
        )
