from __future__ import annotations

from pydantic import BaseModel, Field, ConfigDict
from typing import Any, Dict, List, Tuple


class StylePreset(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(...)
    contrast: float = Field(default=0.0, ge=-1.0, le=1.0)
    saturation: float = Field(default=0.0, ge=-1.0, le=1.0)
    grain: float = Field(default=0.0, ge=0.0, le=1.0)
    color_shift: Tuple[float, float, float] = Field(default=(0.0, 0.0, 0.0))
    tone_curve: str = Field(default="neutral")
    warmth: float = Field(default=0.0, ge=-1.0, le=1.0)
    vignette: float = Field(default=0.0, ge=0.0, le=1.0)
    extra_params: Dict[str, Any] = Field(default_factory=dict)

    def to_parameters(self) -> dict[str, Any]:
        return {
            "style": self.name,
            "contrast": self.contrast,
            "saturation": self.saturation,
            "grain": self.grain,
            "color_shift": list(self.color_shift),
            "tone_curve": self.tone_curve,
            "warmth": self.warmth,
            "vignette": self.vignette,
            **self.extra_params,
        }


STYLE_PRESETS: dict[str, StylePreset] = {
    "vintage": StylePreset(name="vintage", contrast=-0.04, saturation=-0.08, grain=0.10, color_shift=(0.03, 0.00, -0.05), tone_curve="soft", warmth=0.08, vignette=0.06),
    "cinematic": StylePreset(name="cinematic", contrast=0.05, saturation=-0.03, grain=0.06, color_shift=(0.0, 0.01, 0.03), tone_curve="filmic", warmth=-0.02, vignette=0.08),
    "instagram": StylePreset(name="instagram", contrast=0.02, saturation=0.05, grain=0.03, color_shift=(0.01, 0.0, 0.01), tone_curve="clean", warmth=0.03, vignette=0.02),
    "film": StylePreset(name="film", contrast=-0.01, saturation=-0.02, grain=0.12, color_shift=(0.01, 0.0, -0.02), tone_curve="soft", warmth=0.04, vignette=0.05),
    "black_and_white": StylePreset(name="black_and_white", contrast=0.08, saturation=-1.0, grain=0.08, color_shift=(0.0, 0.0, 0.0), tone_curve="monochrome", warmth=0.0, vignette=0.03),
    "warm_portrait": StylePreset(name="warm_portrait", contrast=0.01, saturation=0.02, grain=0.02, color_shift=(0.04, 0.01, -0.03), tone_curve="warm", warmth=0.10, vignette=0.0),
}

STYLE_KEYWORDS: dict[str, List[str]] = {
    "vintage": ["vintage", "retro", "nostalgic"],
    "cinematic": ["cinematic", "movie", "dramatic"],
    "instagram": ["instagram", "social", "feed", "aesthetic"],
    "film": ["film", "analog", "35mm"],
    "black_and_white": ["black and white", "bw", "monochrome", "grayscale"],
    "warm_portrait": ["warm portrait", "warm", "portrait", "skin tone"],
}


def detect_style_presets(prompt: str) -> list[StylePreset]:
    prompt_l = prompt.lower()
    matched: list[StylePreset] = []
    for preset_name, keywords in STYLE_KEYWORDS.items():
        if any(keyword in prompt_l for keyword in keywords):
            matched.append(STYLE_PRESETS[preset_name])
    return matched
