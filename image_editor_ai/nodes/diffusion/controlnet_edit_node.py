from __future__ import annotations

import numpy as np
import cv2

from image_editor_ai.core.base_node import NodeContext
from image_editor_ai.nodes.diffusion.base import DiffusionEditConfig
from image_editor_ai.nodes.diffusion.sdxl_inpaint_node import SDXLInpaintNode


class ControlNetEditNode(SDXLInpaintNode):
    """ControlNet inpaint node with config-driven enablement."""

    def __init__(self, node_name: str, config: DiffusionEditConfig | None = None) -> None:
        super().__init__(node_name=node_name, config=config)

    def _run_diffusion_backend(self, region: np.ndarray, mask: np.ndarray, prompt: str, context: NodeContext) -> np.ndarray:
        try:
            import torch
            from PIL import Image
        except Exception:
            return self._safe_fallback_patch(region, prompt)

        enabled_in_config = bool(self._registry.loader.controlnet_enabled())
        enabled_in_context = bool(context.parameters.get("enable_controlnet", False))
        controlnet_enabled = enabled_in_config and enabled_in_context
        if not controlnet_enabled:
            return self._safe_fallback_patch(region, prompt)

        bbox = self._mask_bbox(mask)
        if bbox is None or region.size == 0:
            return region

        x0, y0, x1, y1 = bbox
        mask_crop = mask[y0:y1, x0:x1]
        if mask_crop.ndim == 3:
            mask_crop = mask_crop[:, :, 0]

        h, w = region.shape[:2]
        out_h = max(64, ((h + 7) // 8) * 8)
        out_w = max(64, ((w + 7) // 8) * 8)

        region_resized = cv2.resize(region, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        image_pil = Image.fromarray(region_resized)

        mask_u8 = (mask_crop > 0).astype(np.uint8) * 255
        mask_resized = cv2.resize(mask_u8, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        mask_pil = Image.fromarray(mask_resized)

        edges = cv2.Canny(region_resized, 100, 200)
        control = np.stack([edges, edges, edges], axis=2)
        control_pil = Image.fromarray(control.astype(np.uint8))

        try:
            pipeline = self._registry.get_controlnet_pipeline()
        except Exception:
            return self._safe_fallback_patch(region, prompt)

        neg_prompt = str(context.parameters.get("negative_prompt", "oversaturated, artifacts, noisy, blurry"))
        seed = int(context.parameters.get("seed", self.config.seed))
        generator = torch.Generator(device=self._registry.device()).manual_seed(seed)
        conditioning_scale = float(
            context.parameters.get(
                "controlnet_conditioning_scale",
                self._registry.loader.controlnet_conditioning_scale(),
            )
        )

        try:
            result = pipeline(
                prompt=prompt,
                negative_prompt=neg_prompt,
                image=image_pil,
                mask_image=mask_pil,
                control_image=control_pil,
                guidance_scale=float(context.parameters.get("guidance_scale", self.config.guidance_scale)),
                num_inference_steps=int(context.parameters.get("steps", self.config.steps)),
                strength=float(context.parameters.get("strength", self.config.strength)),
                controlnet_conditioning_scale=conditioning_scale,
                generator=generator,
            )
            patch = np.array(result.images[0].convert("RGB"), dtype=np.uint8)
            patch = cv2.resize(patch, (w, h), interpolation=cv2.INTER_CUBIC)
            return patch
        except Exception:
            return self._safe_fallback_patch(region, prompt)
        finally:
            self._registry.clear_mps_cache()
