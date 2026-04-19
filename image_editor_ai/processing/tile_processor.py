from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass
class TileProcessorConfig:
    tile_size: int = 1024
    overlap: int = 64
    debug_dir: Optional[str] = None  # Set to a path to enable per-tile debug saves


class TileProcessor:
    """Process large images in overlapping tiles with smooth cosine feathering.

    The feather map uses a cosine taper that reaches *zero* at each tile edge
    (linspace 0→1, not 0.1→1).  This prevents the brightness-amplification
    seam artefact that occurred with the previous 0.1 floor.

    Tile debugging is optional: set ``config.debug_dir`` to save per-tile
    PNGs, weight maps, and a final composite visualisation to that directory.
    """

    def __init__(self, config: TileProcessorConfig | None = None) -> None:
        self.config = config or TileProcessorConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        image: np.ndarray,
        tile_fn: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """Apply *tile_fn* to overlapping tiles and blend results back.

        Also propagates ``tile_x`` and ``tile_y`` indices through the tile_fn
        call signature if the callable accepts keyword arguments.  This allows
        downstream nodes (e.g. ColorGradeNode) to incorporate the tile position
        into their RNG seed for consistent cross-tile noise.
        """
        h, w = image.shape[:2]
        tile = self.config.tile_size
        overlap = self.config.overlap

        out = np.zeros_like(image, dtype=np.float32)
        weight = np.zeros((h, w, 1), dtype=np.float32)

        debug_dir = self.config.debug_dir
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)

        tile_row = 0
        y = 0
        while y < h:
            x = 0
            y1 = min(y + tile, h)
            tile_col = 0
            while x < w:
                x1 = min(x + tile, w)
                patch = image[y:y1, x:x1]

                # Pass tile-position context to the tile_fn so downstream
                # nodes can build position-aware RNG seeds.
                edited = self._call_tile_fn(tile_fn, patch, tile_row, tile_col)
                edited = edited.astype(np.float32)

                wmap = self._feather_map(
                    edited.shape[0], edited.shape[1], overlap,
                    is_top=(y == 0), is_bottom=(y1 == h),
                    is_left=(x == 0), is_right=(x1 == w)
                )

                if debug_dir:
                    self._save_debug_tile(debug_dir, tile_row, tile_col, patch, edited, wmap)

                out[y:y1, x:x1] += edited * wmap
                weight[y:y1, x:x1] += wmap

                tile_col += 1
                if x1 == w:
                    break
                x += tile - overlap

            tile_row += 1
            if y1 == h:
                break
            y += tile - overlap

        merged = out / np.clip(weight, 1e-6, None)
        result = np.clip(merged, 0, 255).astype(np.uint8)

        if debug_dir:
            self._save_debug_composite(debug_dir, image, result, weight)

        return result

    def should_tile(self, graph_spec) -> bool:
        """Return True only when the graph is safe to tile.

        Tiling is safe only when *all* operations target "global" — mask-targeted
        nodes must never be routed through the tile processor because the tile
        processor cannot supply a spatially-correct mask slice per tile.

        If any operation targets a non-global mask label, tiling is disabled so
        the caller can use the masked/global split strategy instead.
        """
        has_diffusion = False
        all_global = True

        for stage in graph_spec.stages:
            for op in stage.operations:
                if op.target != "global":
                    all_global = False
                if "diffusion" in op.node or "controlnet" in op.node:
                    has_diffusion = True

        # Diffusion nodes cannot be tiled (latent space coherence requirement).
        if has_diffusion:
            return False
        # Any mask-targeted op makes tiling unsafe without a graph split.
        if not all_global:
            return False
        return True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _call_tile_fn(
        tile_fn: Callable,
        patch: np.ndarray,
        tile_row: int,
        tile_col: int,
    ) -> np.ndarray:
        """Call tile_fn with positional context when the signature supports it."""
        import inspect
        try:
            sig = inspect.signature(tile_fn)
            if len(sig.parameters) >= 3:
                return tile_fn(patch, tile_row, tile_col)
        except (ValueError, TypeError):
            pass
        return tile_fn(patch)

    def _feather_map(self, h: int, w: int, overlap: int, is_top: bool = False, is_bottom: bool = False, is_left: bool = False, is_right: bool = False) -> np.ndarray:
        """Build a per-tile weight map with a smooth cosine taper at each edge.

        The cosine taper goes from 0.0 at the tile edge to 1.0 at the interior.
        To avoid weight-floor amplification at the global image boundaries,
        tapering is disabled on the outer edges (returns 1.0).
        """
        y = np.ones((h,), dtype=np.float32)
        x = np.ones((w,), dtype=np.float32)
        edge = max(1, min(overlap, h // 2, w // 2))

        # Cosine ramp: 0.0 → 1.0, smooth S-curve, no flat floor
        ramp = ((1.0 - np.cos(np.linspace(0.0, np.pi, edge))) / 2.0).astype(np.float32)

        if not is_top:
            y[:edge] = np.minimum(y[:edge], ramp)
        if not is_bottom:
            y[-edge:] = np.minimum(y[-edge:], ramp[::-1])
        if not is_left:
            x[:edge] = np.minimum(x[:edge], ramp)
        if not is_right:
            x[-edge:] = np.minimum(x[-edge:], ramp[::-1])

        wmap = np.outer(y, x)
        return wmap[:, :, None]

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _save_debug_tile(
        debug_dir: str,
        row: int,
        col: int,
        before: np.ndarray,
        after: np.ndarray,
        wmap: np.ndarray,
    ) -> None:
        prefix = os.path.join(debug_dir, f"tile_r{row:03d}_c{col:03d}")
        cv2.imwrite(f"{prefix}_before.png", cv2.cvtColor(before, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{prefix}_after.png", cv2.cvtColor(after.astype(np.uint8), cv2.COLOR_RGB2BGR))
        # Normalise weight map to uint8 for visualisation
        wmap_vis = (wmap[:, :, 0] * 255).astype(np.uint8)
        cv2.imwrite(f"{prefix}_weight.png", wmap_vis)

    @staticmethod
    def _save_debug_composite(
        debug_dir: str,
        original: np.ndarray,
        merged: np.ndarray,
        weight: np.ndarray,
    ) -> None:
        cv2.imwrite(
            os.path.join(debug_dir, "tile_merge_original.png"),
            cv2.cvtColor(original, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            os.path.join(debug_dir, "tile_merge_result.png"),
            cv2.cvtColor(merged, cv2.COLOR_RGB2BGR),
        )
        # Weight coverage map
        wmap_vis = np.clip(weight[:, :, 0] / np.max(weight + 1e-9) * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(debug_dir, "tile_weight_coverage.png"), wmap_vis)
