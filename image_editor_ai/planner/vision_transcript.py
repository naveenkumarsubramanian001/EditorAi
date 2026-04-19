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

    def __init__(self, model_registry=None):
        self.registry = model_registry

    def generate(self, image: np.ndarray) -> VisionTranscript:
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
                
            clip_model, clip_processor = self.registry.get_clip()
            
            import torch
            from PIL import Image
            import cv2
            
            # Downsample for faster VLM processing
            max_dim = 1024
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                preview = cv2.resize(image, (int(w * scale), int(h * scale)))
            else:
                preview = image

            pil_image = Image.fromarray(preview.astype(np.uint8))
            
            # --- Primary: Try Moondream VLM ---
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
        except Exception:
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
