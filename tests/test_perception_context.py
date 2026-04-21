from __future__ import annotations

import numpy as np

from image_editor_ai.perception.context_builder import StructuredContextBuilder
from image_editor_ai.perception.image_stats import ImageStatsExtractor
from image_editor_ai.perception.visual_interrogation import VisualInterrogationAgent


def test_image_stats_extractor_ranges() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[:, :64] = [32, 64, 96]
    image[:, 64:] = [192, 180, 170]

    stats = ImageStatsExtractor().extract(image)

    assert 0.0 <= stats.brightness_mean <= 1.0
    assert 0.0 <= stats.contrast <= 1.0
    assert 0.0 <= stats.saturation <= 1.0
    assert 0.0 <= stats.noise_level <= 1.0
    assert 0.0 <= stats.sharpness <= 1.0
    assert 0.0 <= stats.dynamic_range <= 1.0


def test_context_builder_aggregates_interrogation_and_stats() -> None:
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[:, :] = [120, 110, 100]
    stats = ImageStatsExtractor().extract(image)

    interrogation = VisualInterrogationAgent(max_questions=6).interrogate(
        image=image,
        prompt="brighten face and blur background",
        transcript_summary="portrait of one person in outdoor scene",
        image_stats=stats,
    )

    ctx = StructuredContextBuilder().build(
        transcript_summary="portrait of one person in outdoor scene",
        interrogation=interrogation,
        image_stats=stats,
        available_labels=["root", "subject_face", "background"],
    )

    data = ctx.to_dict()
    assert data["lighting"] in {"bright daylight", "balanced", "low light"}
    assert isinstance(data["dominant_objects"], list)
    assert "image_stats" in data
    assert data["available_labels"] == ["root", "subject_face", "background"]
