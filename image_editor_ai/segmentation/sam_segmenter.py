from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class CandidateMask:
    label_hint: str
    mask: np.ndarray
    bbox: tuple[int, int, int, int]


class SamSegmenter:
    """SAM wrapper stub.

    Replace this with a real Segment Anything inference backend.
    """

    def segment(self, image: np.ndarray) -> List[CandidateMask]:
        h, w = image.shape[:2]
        full = np.ones((h, w), dtype=np.uint8) * 255

        subject = np.zeros((h, w), dtype=np.uint8)
        sx0, sx1 = int(0.25 * w), int(0.75 * w)
        sy0, sy1 = int(0.15 * h), int(0.9 * h)
        subject[sy0:sy1, sx0:sx1] = 255

        background = (full - subject).clip(0, 255).astype(np.uint8)

        return [
            CandidateMask("root", full, (0, 0, w, h)),
            CandidateMask("subject", subject, (sx0, sy0, sx1, sy1)),
            CandidateMask("background", background, (0, 0, w, h)),
        ]
