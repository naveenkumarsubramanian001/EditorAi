from __future__ import annotations

from image_editor_ai.planner.style_presets import STYLE_PRESETS, detect_style_presets


def test_detect_style_presets_matches_keywords() -> None:
    prompt = "Create a warm vintage instagram portrait"
    presets = detect_style_presets(prompt)
    names = [preset.name for preset in presets]
    assert "vintage" in names
    assert "instagram" in names
    assert "warm_portrait" in names


def test_style_preset_parameters_are_safe() -> None:
    preset = STYLE_PRESETS["cinematic"]
    params = preset.to_parameters()
    assert -1.0 <= params["saturation"] <= 1.0
    assert "tone_curve" in params
