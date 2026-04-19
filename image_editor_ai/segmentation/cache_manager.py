from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

import numpy as np

from image_editor_ai.segmentation.sam_segmenter import CandidateMask


@dataclass
class SegmentationCacheManager:
    """Image-hash based cache for segmentation results across retries."""

    cache: dict[str, dict[str, Any]] = field(default_factory=dict)

    def image_hash(self, image: np.ndarray) -> str:
        digest = hashlib.sha1()
        digest.update(image[::4, ::4].tobytes())
        digest.update(str(image.shape).encode("utf-8"))
        return digest.hexdigest()

    def get(self, image: np.ndarray) -> dict[str, Any] | None:
        return self.cache.get(self.image_hash(image))

    def set(self, image: np.ndarray, candidates: list[CandidateMask], tree: Any | None = None) -> None:
        self.cache[self.image_hash(image)] = {
            "candidates": candidates,
            "tree": tree,
        }
