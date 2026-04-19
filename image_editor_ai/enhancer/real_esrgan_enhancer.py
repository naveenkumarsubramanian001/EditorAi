from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from image_editor_ai.enhancer.pipeline import EnhancerPipeline, EnhancerStageConfig


@dataclass
class EnhancerConfig:
    model_name: str = "realesrgan-x2-stub"
    upscale_factor: int = 1
    enable_face_restore: bool = False
    enable_sharpen: bool = False
    enable_denoise: bool = False
    enable_super_resolution: bool = False
    enable_tone_clamp: bool = True


class BaseEnhancer(ABC):
    @abstractmethod
    def enhance(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RealESRGANEnhancer(BaseEnhancer):
    """Safe enhancer wrapper around a modular enhancement pipeline."""

    def __init__(self, config: EnhancerConfig | None = None) -> None:
        self.config = config or EnhancerConfig()
        self.pipeline = EnhancerPipeline(
            EnhancerStageConfig(
                optional_super_resolution=self.config.enable_super_resolution,
                optional_denoise=self.config.enable_denoise,
                optional_sharpen=self.config.enable_sharpen,
                optional_face_restore=self.config.enable_face_restore,
                tone_preserving_color_clamp=self.config.enable_tone_clamp,
            )
        )

    def enhance(self, image: np.ndarray) -> np.ndarray:
        work = image
        if self.config.upscale_factor > 1 and self.config.enable_super_resolution:
            work = self.pipeline._optional_super_resolution(work)
        return self.pipeline.run(work)
