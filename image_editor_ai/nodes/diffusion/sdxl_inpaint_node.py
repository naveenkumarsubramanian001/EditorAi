from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from image_editor_ai.core.base_node import NodeContext
from image_editor_ai.models import get_model_registry
from image_editor_ai.nodes.diffusion.base import DiffusionEditConfig, DiffusionEditNode


class SDXLInpaintNode(DiffusionEditNode):
    """Runs SDXL inpainting on a masked region and returns a patched region."""

    def __init__(self, node_name: str, config: DiffusionEditConfig | None = None) -> None:
        super().__init__(node_name=node_name, config=config)
        self._registry = get_model_registry()

    def process(self, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> np.ndarray:
        if target_mask is None:
            return image

        prompt = str(context.parameters.get("prompt", context.parameters.get("style", "")))
        bbox = self._mask_bbox(target_mask)
        if bbox is None:
            return image

        x0, y0, x1, y1 = bbox
        pad = int(context.parameters.get("context_padding", 128))
        h, w = image.shape[:2]
        px0 = max(0, x0 - pad)
        py0 = max(0, y0 - pad)
        px1 = min(w, x1 + pad)
        py1 = min(h, y1 + pad)

        context_region = image[py0:py1, px0:px1]
        context_mask = target_mask[py0:py1, px0:px1]
        generated_context = self._generate_patch(context_region, context_mask, prompt, context)

        full_canvas = image.copy()
        full_canvas[py0:py1, px0:px1] = generated_context
        return self._blend(image, full_canvas, target_mask)

    def _blend(self, base: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
        from image_editor_ai.utils.mask_utils import blend_with_mask

        return blend_with_mask(
            base=base,
            edited=edited,
            mask=mask,
            feather_sigma=self.config.feather_sigma,
            use_linear_space=True,
            use_poisson=self.config.use_poisson_blend,
        )

    def _run_diffusion_backend(self, region: np.ndarray, mask: np.ndarray, prompt: str, context: NodeContext) -> np.ndarray:
        try:
            import torch
            from PIL import Image
        except Exception as exc:
            if not self._registry.loader.dev_mode():
                raise RuntimeError("SDXL backend is required in strict mode. Run --install_models") from exc
            return self._safe_fallback_patch(region, prompt)

        if region.size == 0:
            return region

        bbox = self._mask_bbox(mask)
        if bbox is None:
            return region

        x0, y0, x1, y1 = bbox
        mask_crop = mask[y0:y1, x0:x1]
        if mask_crop.ndim == 3:
            mask_crop = mask_crop[:, :, 0]

        h, w = region.shape[:2]
        out_h = max(64, ((h + 7) // 8) * 8)
        out_w = max(64, ((w + 7) // 8) * 8)

        image_pil = Image.fromarray(cv2.resize(region, (out_w, out_h), interpolation=cv2.INTER_CUBIC))
        mask_u8 = (mask_crop > 0).astype(np.uint8) * 255
        mask_pil = Image.fromarray(cv2.resize(mask_u8, (out_w, out_h), interpolation=cv2.INTER_NEAREST))

        pipeline = self._registry.get_diffusion_pipeline()
        if pipeline is None:
            if not self._registry.loader.dev_mode():
                raise RuntimeError("SDXL pipeline unavailable in strict mode")
            return self._safe_fallback_patch(region, prompt)
        neg_prompt = str(context.parameters.get("negative_prompt", "oversaturated, artifacts, color clipping"))

        seed = int(context.parameters.get("seed", self.config.seed))
        generator = torch.Generator(device=self._registry.device()).manual_seed(seed)

        result = pipeline(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=image_pil,
            mask_image=mask_pil,
            guidance_scale=float(context.parameters.get("guidance_scale", self.config.guidance_scale)),
            num_inference_steps=int(context.parameters.get("steps", self.config.steps)),
            strength=float(context.parameters.get("strength", self.config.strength)),
            generator=generator,
        )

        patch = np.array(result.images[0].convert("RGB"), dtype=np.uint8)
        patch = cv2.resize(patch, (w, h), interpolation=cv2.INTER_CUBIC)
        self._registry.clear_mps_cache()
        return patch
