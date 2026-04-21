from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from image_editor_ai.perception.image_stats import ImageStats
from image_editor_ai.perception.scene_graph import SceneGraph
from image_editor_ai.perception.visual_interrogation import VisualInterrogationResult


@dataclass
class StructuredImageContext:
    scene_summary: str
    lighting: str
    noise_level: str
    background_complexity: str
    subject_count: int
    dominant_objects: list[str]
    image_stats: ImageStats
    available_labels: list[str] = field(default_factory=list)
    scene_graph: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_summary": self.scene_summary,
            "lighting": self.lighting,
            "noise_level": self.noise_level,
            "background_complexity": self.background_complexity,
            "subject_count": self.subject_count,
            "dominant_objects": self.dominant_objects,
            "image_stats": {
                "brightness_mean": self.image_stats.brightness_mean,
                "contrast": self.image_stats.contrast,
                "saturation": self.image_stats.saturation,
                "noise_level": self.image_stats.noise_level,
                "sharpness": self.image_stats.sharpness,
                "dynamic_range": self.image_stats.dynamic_range,
            },
            "available_labels": self.available_labels,
            "scene_graph": self.scene_graph,
        }


class StructuredContextBuilder:
    """Compose transcript, interrogation, stats and labels into planner context."""

    def build(
        self,
        transcript_summary: str,
        interrogation: VisualInterrogationResult,
        image_stats: ImageStats,
        available_labels: list[str],
        scene_graph: SceneGraph | None = None,
    ) -> StructuredImageContext:
        return StructuredImageContext(
            scene_summary=transcript_summary,
            lighting=interrogation.lighting,
            noise_level=interrogation.noise_level,
            background_complexity=interrogation.background_complexity,
            subject_count=interrogation.subject_count,
            dominant_objects=interrogation.dominant_objects,
            image_stats=image_stats,
            available_labels=list(available_labels or []),
            scene_graph=scene_graph.to_dict() if scene_graph is not None else None,
        )
