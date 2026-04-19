from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from image_editor_ai.segmentation.sam_segmenter import CandidateMask


@dataclass
class FaceDetectorConfig:
    min_size_ratio: float = 0.06


class FaceDetector:
    def __init__(self, config: FaceDetectorConfig | None = None) -> None:
        self.config = config or FaceDetectorConfig()
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)

    def detect_face_mask(self, image: np.ndarray) -> CandidateMask | None:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
        if len(faces) == 0:
            return None

        h, w = image.shape[:2]
        x, y, fw, fh = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[0]
        if fw < int(w * self.config.min_size_ratio) or fh < int(h * self.config.min_size_ratio):
            return None

        mask = np.zeros((h, w), dtype=np.uint8)
        x0, y0 = max(int(x), 0), max(int(y), 0)
        x1, y1 = min(int(x + fw), w), min(int(y + fh), h)
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
        return CandidateMask("subject_face", mask, (x0, y0, x1, y1))
