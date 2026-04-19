from __future__ import annotations

import numpy as np

from image_editor_ai.safety.input_validator import InputValidator


def test_input_validator_repairs_corrupt_pixels() -> None:
    image = np.zeros((520, 520, 3), dtype=np.float32)
    image[10:20, 10:20, :] = np.nan

    validator = InputValidator()
    result = validator.validate(image=image.astype(np.float32), image_path=None)

    assert result.accepted is True
    assert result.image.shape[2] == 3
    assert np.isfinite(result.image.astype(np.float32)).all()
    assert "CORRUPTION_DETECTED" in result.status_codes
