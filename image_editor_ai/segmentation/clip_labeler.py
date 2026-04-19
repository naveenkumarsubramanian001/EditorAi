from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from image_editor_ai.models import get_model_registry
from image_editor_ai.segmentation.sam_segmenter import CandidateMask


@dataclass
class ClipLabelerConfig:
    model_name: str = "openai/clip-vit-large-patch14"
    candidate_labels: tuple[str, ...] = (
        "background",
        "subject",
        "subject_face",
        "subject_skin",
        "hair",
        "clothes",
        "tshirt",
        "sky",
        "object",
    )


class ClipMaskLabeler:
    """CLIP-based region labeler with heuristic fallback."""

    def __init__(self, config: ClipLabelerConfig | None = None) -> None:
        self.config = config or ClipLabelerConfig()
        self._registry = get_model_registry()

    def classify(self, image: np.ndarray, candidates: List[CandidateMask]) -> List[CandidateMask]:
        try:
            model, processor = self._registry.get_clip()
        except Exception:
            if not self._registry.loader.dev_mode():
                raise
            return self._heuristic_classify(candidates)

        labeled: List[CandidateMask] = []
        for idx, cand in enumerate(candidates):
            label, confidence = self.classify_mask_region(image, cand, model=model, processor=processor)
            if label is None:
                labeled.append(cand)
                continue

            # Keep root if it already exists.
            final_label = cand.label_hint if cand.label_hint == "root" else label
            classified = CandidateMask(final_label, cand.mask, cand.bbox)
            setattr(classified, "label_confidence", float(confidence))
            labeled.append(classified)

            if idx == 0 and final_label != "root":
                labeled[0] = CandidateMask("root", cand.mask, cand.bbox)

        self._registry.clear_mps_cache()
        return labeled

    def classify_mask_region(
        self,
        image: np.ndarray,
        candidate: CandidateMask,
        model=None,
        processor=None,
    ) -> tuple[str | None, float]:
        crop = self._crop_masked_region(image, candidate.mask)
        if crop is None:
            return None, 0.0

        try:
            import torch

            model = model or self._registry.get_clip()[0]
            processor = processor or self._registry.get_clip()[1]
            inputs = processor(
                text=list(self.config.candidate_labels),
                images=crop,
                return_tensors="pt",
                padding=True,
            )
            device = self._registry.device()
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1)[0].detach().float().cpu().numpy()
            idx = int(np.argmax(probs))
            return self.config.candidate_labels[idx], float(probs[idx])
        except Exception:
            if not self._registry.loader.dev_mode():
                raise
            return "object", 0.2

    def score_prompt_alignment(self, image: np.ndarray, prompt: str) -> float:
        try:
            import torch

            model, processor = self._registry.get_clip()
            inputs = processor(text=[prompt], images=image, return_tensors="pt", padding=True)
            device = self._registry.device()
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                score = outputs.logits_per_image.softmax(dim=1)[0, 0].detach().float().cpu().item()
            return float(np.clip(score, 0.0, 1.0))
        except Exception:
            if not self._registry.loader.dev_mode():
                raise
            return 0.5
        finally:
            self._registry.clear_mps_cache()

    def _heuristic_classify(self, candidates: List[CandidateMask]) -> List[CandidateMask]:
        labeled: List[CandidateMask] = []
        for idx, c in enumerate(candidates):
            label = c.label_hint
            if idx == 0:
                label = "root"
            elif "background" in c.label_hint:
                label = "background"
            elif "subject" in c.label_hint:
                label = "subject"
            elif label.startswith("region"):
                label = "object"
            labeled.append(CandidateMask(label, c.mask, c.bbox))
        return labeled

    def _crop_masked_region(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        return image[y0 : y1 + 1, x0 : x1 + 1]
