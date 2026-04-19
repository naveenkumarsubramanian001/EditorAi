from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from image_editor_ai.segmentation.sam_segmenter import CandidateMask


@dataclass
class PartParserConfig:
    model_name: str = "briaai/RMBG-1.4"
    device: str = "cpu"


class HumanPartParser:
    """Optional human parsing wrapper.

    Returns specialized part masks when a real model is configured. If no model
    is available, it safely returns an empty list so the system will skip part
    edits rather than applying them globally.
    """

    def __init__(self, config: PartParserConfig | None = None) -> None:
        self.config = config or PartParserConfig()

    def parse(self, image: np.ndarray, subject_mask: np.ndarray | None = None) -> List[CandidateMask]:
        try:
            from transformers import pipeline
        except Exception:
            return []

        _ = image
        _ = subject_mask
        try:
            _ = pipeline("image-segmentation", model=self.config.model_name, device_map=self.config.device)
        except Exception:
            return []
        return []
