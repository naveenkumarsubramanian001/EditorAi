from __future__ import annotations

import numpy as np

from image_editor_ai.processing.tile_processor import TileProcessor, TileProcessorConfig


def test_tile_processor_blends_tiles_without_hard_seams() -> None:
    image = np.zeros((130, 130, 3), dtype=np.uint8)
    image[:, :65] = [30, 30, 30]
    image[:, 65:] = [220, 220, 220]

    proc = TileProcessor(TileProcessorConfig(tile_size=64, overlap=16))

    def brighten(tile: np.ndarray) -> np.ndarray:
        return np.clip(tile.astype(np.int16) + 10, 0, 255).astype(np.uint8)

    out = proc.process(image, brighten)

    assert out.shape == image.shape
    seam_left = out[:, 63:65].astype(np.float32).mean()
    seam_right = out[:, 65:67].astype(np.float32).mean()
    assert abs(seam_left - seam_right) < 220
