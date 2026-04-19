from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import cv2
import numpy as np

from image_editor_ai.core.base_node import BaseNode, NodeContext
from image_editor_ai.utils.color_management import linear_to_srgb, srgb_to_linear
from image_editor_ai.utils.mask_utils import blend_with_mask


@dataclass
class DiffusionEditConfig:
    model_path: str | None = None
    lora_weights: str | None = None
    controlnet_weights: str | None = None
    guidance_scale: float = 4.5
    steps: int = 20
    strength: float = 0.65
    seed: int = 42
    use_poisson_blend: bool = False
    feather_sigma: float = 7.0
    extra: Dict[str, Any] = field(default_factory=dict)


class DiffusionEditNode(BaseNode):
    """Base interface for future diffusion-based masked edit nodes."""

    def __init__(self, node_name: str, config: DiffusionEditConfig | None = None) -> None:
        super().__init__(node_name=node_name)
        self.config = config or DiffusionEditConfig()

    def process(self, image: np.ndarray, target_mask: Optional[np.ndarray], context: NodeContext) -> np.ndarray:
        prompt = str(context.parameters.get("prompt", context.parameters.get("style", "")))
        if target_mask is None:
            return image

        bbox = self._mask_bbox(target_mask)
        region = self._extract_region(image, target_mask)
        generated = self._generate_patch(region, target_mask, prompt, context)
        full_canvas = image.copy()
        if bbox is not None and generated.shape[:2] == region.shape[:2]:
            x0, y0, x1, y1 = bbox
            full_canvas[y0:y1, x0:x1] = generated
        else:
            full_canvas = generated if generated.shape == image.shape else image.copy()
        return blend_with_mask(
            base=image,
            edited=full_canvas,
            mask=target_mask,
            feather_sigma=self.config.feather_sigma,
            use_linear_space=True,
            use_poisson=self.config.use_poisson_blend,
        )

    def _extract_region(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        bbox = self._mask_bbox(mask)
        if bbox is None:
            return image
        x0, y0, x1, y1 = bbox
        return image[y0:y1, x0:x1]

    def _mask_bbox(self, mask: np.ndarray) -> tuple[int, int, int, int] | None:
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        return x0, y0, x1 + 1, y1 + 1

    def _generate_patch(self, region: np.ndarray, mask: np.ndarray, prompt: str, context: NodeContext) -> np.ndarray:
        """Return a safe fallback patch when diffusion backends are unavailable."""

        try:
            return self._run_diffusion_backend(region=region, mask=mask, prompt=prompt, context=context)
        except Exception:
            return self._safe_fallback_patch(region, prompt)

    def _safe_fallback_patch(self, region: np.ndarray, prompt: str) -> np.ndarray:
        linear = srgb_to_linear(region)
        tint = np.array([1.02, 1.0, 0.98], dtype=np.float32)
        if any(word in prompt.lower() for word in ("warm", "vintage", "film", "instagram")):
            tint = np.array([1.04, 1.01, 0.95], dtype=np.float32)
        elif any(word in prompt.lower() for word in ("cool", "teal", "blue")):
            tint = np.array([0.96, 1.0, 1.04], dtype=np.float32)
        tinted = np.clip(linear * tint, 0.0, 1.0)
        return linear_to_srgb(tinted)

    @abstractmethod
    def _run_diffusion_backend(self, region: np.ndarray, mask: np.ndarray, prompt: str, context: NodeContext) -> np.ndarray:
        raise NotImplementedError
