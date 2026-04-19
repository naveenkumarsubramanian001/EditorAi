from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from image_editor_ai.models import get_model_registry
from image_editor_ai.segmentation.sam_segmenter import CandidateMask, SamSegmenter
from image_editor_ai.utils.logger import get_logger


@dataclass
class SamWrapperConfig:
    checkpoint_path: str | None = None
    model_type: str = "vit_b"
    device: str = "cpu"


class SamModelWrapper:
    """Production SAM wrapper with safe fallback to the local stub segmenter."""

    def __init__(self, config: SamWrapperConfig | None = None) -> None:
        self.config = config or SamWrapperConfig()
        self._fallback = SamSegmenter()
        self._registry = get_model_registry()
        self.logger = get_logger("sam_wrapper")

    def segment(self, image: np.ndarray) -> List[CandidateMask]:
        try:
            backend = self._registry.get_sam()
            if hasattr(backend, "generate"):
                masks = backend.generate(image)
            else:
                masks = self._run_sam_v3_pipeline(backend, image)
        except Exception as exc:
            if self._registry.loader.dev_mode():
                self.logger.warning("SAM backend failed; using fallback segmenter: %s", exc)
                return self._fallback.segment(image)
            raise
        finally:
            self._registry.clear_mps_cache()

        h, w = image.shape[:2]
        output: List[CandidateMask] = [
            CandidateMask("root", np.ones((h, w), dtype=np.uint8) * 255, (0, 0, w, h))
        ]

        for i, item in enumerate(masks):
            seg = (item["segmentation"].astype(np.uint8) * 255).astype(np.uint8)
            x, y, bw, bh = item["bbox"]
            output.append(
                CandidateMask(
                    label_hint=f"region_{i}",
                    mask=seg,
                    bbox=(int(x), int(y), int(x + bw), int(y + bh)),
                )
            )

        areas = sorted([int((c.mask > 0).sum()) for c in output[1:]], reverse=True)
        self.logger.info("sam masks=%d area_top5=%s", len(output) - 1, areas[:5])

        return output

    def _run_sam_v3_pipeline(self, segmenter, image: np.ndarray) -> list[dict]:
        from PIL import Image
        import cv2

        original_h, original_w = image.shape[:2]
        max_side = 1024
        scale = min(1.0, max_side / float(max(original_h, original_w)))
        if scale < 1.0:
            resized_w = max(1, int(round(original_w * scale)))
            resized_h = max(1, int(round(original_h * scale)))
            inference_image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        else:
            inference_image = image
            resized_h, resized_w = original_h, original_w

        out = segmenter(Image.fromarray(inference_image))
        if isinstance(out, dict):
            masks = out.get("masks", [])
        elif isinstance(out, list) and out and isinstance(out[0], dict) and "masks" in out[0]:
            masks = out[0].get("masks", [])
        else:
            masks = out if isinstance(out, list) else []

        parsed: list[dict] = []
        for m in masks:
            if hasattr(m, "numpy"):
                seg = m.numpy()
            else:
                seg = np.array(m)
            if seg.ndim == 3:
                seg = seg[0]
            
            # Ensure uint8 for OpenCV operations
            if seg.dtype == bool:
                seg = seg.astype(np.uint8) * 255
            elif seg.dtype == float or seg.max() <= 1.0:
                seg = (seg * 255).astype(np.uint8)
            else:
                seg = seg.astype(np.uint8)
            
            # Rescale mask to original image size if needed
            if seg.shape[:2] != (original_h, original_w):
                # Use nearest neighbor for mask rescaling to preserve binary structure
                seg = cv2.resize(seg, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # Convert to binary bool
            seg = (seg > 128).astype(bool)
            ys, xs = np.where(seg)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            parsed.append(
                {
                    "segmentation": seg,
                    "bbox": [x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)],
                }
            )
        return parsed
