# Artifact Root-Cause Analysis Report
## EditorAi Pipeline — Circular White Light Spot Artifacts

**Generated:** 2026-04-12  
**Analyst:** Forensic pipeline audit (no code modified)  
**Symptom:** Circular white / blown-out bright round highlights in final output image

---

## Executive Summary

The circular white artifacts are **not produced by a single bug** but are the convergence of **three compounding issues** that strike simultaneously due to an **architecture-level design flaw**:

1. **The tile processor is invoked on a large image (3000×4500) despite the graph having mask-targeted nodes** — the mask context is `None` inside each tile, so the `face_brightness`, `vibrance`, and `background_blur` nodes are skipped silently but the global nodes (`denoise`, `exposure_adjust`, `color_grade`) run on every individual tile **independently**.
2. **The `ColorGradeNode` applies a `grain` noise field using a fixed RNG seed (42) scoped to the full image shape** — when the same op runs tile-by-tile, each tile generates its own full-image-shaped noise array, but only the tile-sized slice of it is applied. The implicit numpy broadcast is wrong: the shape mismatch falls silently because `edited.shape` matches `noise.shape` only when the tile is exactly the same size as the full image.
3. **The tile `_feather_map` uses `linspace(0.1, 1.0, edge)` with a minimum weight of `0.1`** — tile boundaries are blended with a weight floor of 0.1, not 0. When pixel values at the tile edge approach 255 in linear space and the feather produces a weighted sum, the re-normalisation in `out / weight` amplifies these edge pixels, creating periodic bright blobs at overlapping tile junctions.

Taken together these three effects produce **periodic, grid-aligned circular bright spots** at tile boundaries, rendered at positions spaced exactly `(tile_size - overlap)` = 960 pixels apart in both X and Y.

---

## Stage-by-Stage Trace

### ✅ Stage 1 — Input Validator (`input_validator.py`)

- **Status:** Clean. No artifacts introduced.
- The 3000×4500 PNG image is loaded correctly, channel order intact.
- Max-side = 4500 > max_resolution (4096) → **`TILE_MODE_ENABLED`** status code set.
- `tile_mode = True` propagates into `PipelineGuardState`.

**Finding:** Tile mode is correctly detected here, but the subsequent tile routing is architecturally flawed (see below).

---

### ✅ Stage 2 — Segmentation (SAM + CLIP, `sam_wrapper.py`, `clip_labeler.py`)

- **Status:** Clean at the segmentation level.
- SAM runs on a downscale of the image (max_side=1024), produces masks.
- All non-root masks fall below `min_area_ratio` (0.5% of image) after pruning.
- Execution report confirms: `"mask_count": 0`, only `"root"` node in mask tree.
- Status codes confirm: `NO_SUBJECTS_DETECTED`, all subject masks dropped.

**Finding:** Segmentation is functionally intact but produces an effectively empty mask tree. All downstream mask-targeted nodes (`face_brightness`, `vibrance`, `background_blur`) are **silently skipped** due to missing mask labels. This is safe but leaves only global nodes running, maximising tile-mode exposure.

---

### ⚠️ Stage 3 — Tile Mode Entry (`pipeline.py:_execute_tile_mode`, `tile_processor.py`)

**This is the architectural origin point of the artifact.**

`pipeline.py` line 137–138:
```python
if safety_state.tile_mode and self.pipeline_guard.tile_processor.should_tile(working_graph_spec):
    execution = self._execute_tile_mode(...)
```

`tile_processor.py:should_tile()` (line 48–62) returns `True` when:
- Not `all_global = True` AND no diffusion nodes.

The graph has operations with `target == "subject_face"`, `"tshirt"`, `"background"` — so `all_global` is `False`.  
No diffusion nodes are present. Therefore `should_tile()` returns **`True`.**

The `_execute_tile_mode` lambda (line 249–254):
```python
tile_fn = lambda patch: self.graph_executor.execute(
    graph_spec=graph_spec,
    image=patch,
    mask_tree=None,          # ← CRITICAL: mask tree is dropped
    collect_intermediate=False,
).image
```

**`mask_tree=None` is passed to every tile.** This means inside each tile:
- The node graph has operations targeting `subject_face`, `tshirt`, `background`.
- `_run_operation` (line 91) checks `mask_tree is not None and op.target != "global"`, which is `False` when `mask_tree=None` — so **all mask-targeted nodes execute unconditionally on every tile.**
- Furthermore `target_mask` is `None`, so every node that calls `blend_with_mask(image, edited, None)` with `mask=None` returns `edited` directly — **the entire tile is overwritten** by the node's effect.

The `face_brightness` node therefore brightens **the full image area** of every tile instead of just the face region. Because the tiles overlap with non-uniform feather weights, bright zones are composited multiple times with different normalisation denominators — resulting in circular/blob-shaped over-bright regions at tile intersections.

**Root cause:** `_execute_tile_mode` strips the `mask_tree`, making all mask-targeted nodes become unconditional global effects.

---

### 🔴 Stage 4 — Tile Feathering Bug (`tile_processor.py:_feather_map`)

`tile_processor.py` line 68:
```python
ramp = np.linspace(0.1, 1.0, edge, dtype=np.float32)
```

**Bug:** The ramp floor is `0.1` not `0.0`. At tile stiching boundaries, the normalising denominator (`weight`) never reaches zero, but the numerator accumulates weighted pixel values where overlapping tiles have both `0.1 < weight < 1.0`. After normalisation:

```
merged = out / clip(weight, 1e-6, None)
```

When `face_brightness` (or `exposure_adjust`) lifts pixel values upward by even a tiny amount, the repeated accumulation at the seam where two bright tile-edge contributions overlap yields a localised bright streak, not a smooth gradient. The circular appearance comes from the outer-product structure of `wmap = np.outer(y, x)` — both X and Y ramps produce the same symmetric pattern, making the seam appear as a circular bright ellipse.

**Correct behaviour:** The ramp should be `np.linspace(0.0, 1.0, edge)` for a proper cosine/linear blend that starts from zero contribution at the tile edge.

---

### 🔴 Stage 5 — Color Grade Noise Shape Mismatch (`color_node.py`)

`color_node.py` line 57:
```python
noise = np.random.default_rng(42).normal(0.0, grain * 12.0, size=edited.shape).astype(np.float32)
```

`edited.shape` here is the **tile shape**, not the full image shape.  
When the same `graph_spec` operation runs on each tile with seed=42, every tile produces a fresh independent noise field of shape `(tile_h, tile_w, 3)`. The noise is not consistent across tiles — adjacent tiles have unrelated grain patterns at their seams, creating visible discontinuities that after feathering appear as localised bright/dark blobs.

Additionally: because the `ColorGradeNode` accumulates these changes *before* invoking `blend_with_mask`, and `blend_with_mask` returns the `edited` image directly when `mask=None` (mask-tree stripped), the full grain is applied globally to every tile — compounding the tile-boundary inconsistency.

---

### ✅ Stage 6 — Diffusion Inpaint (`sdxl_inpaint_node.py`)

- **Status:** Clean. Not involved in the artifact.
- `diffusion_node_execution_time_ms = 0.0` in the execution report confirms no SDXL call was made.
- Fallback path `_safe_fallback_patch` was not triggered either.

---

### ✅ Stage 7 — Mask Blending (`mask_utils.py`)

- **Status:** Clean when called correctly.
- `blend_with_mask` with `use_linear_space=True` is mathematically correct.
- `srgb_to_linear` / `linear_to_srgb` are correct IEC 61966-2-1 implementations with proper clipping on both ends.
- The problem is that `blend_with_mask` is called with `mask=None` in tile mode (mask_tree stripped), returning `edited` directly — bypassing all blending.

---

### ✅ Stage 8 — Color Space Conversions (`color_management.py`)

- **Status:** Clean. No gamma-doubling or HDR blowout.
- `srgb_to_linear` clips input to `[0.0, 1.0]` before applying the transfer function.
- `linear_to_srgb` clips output before converting to uint8.
- `tone_map_reinhard` in enhancer correctly handles any over-range linear values.

---

### ✅ Stage 9 — Enhancer (`enhancer/pipeline.py`, `real_esrgan_enhancer.py`)

- **Status:** Passes the artifacts through but does not originate them.
- `optional_sharpen = False` → `_safe_sharpen` not called.
- `optional_super_resolution = False` → no upscale.
- `_color_safe_finish` applies `tone_map_reinhard(white_point=1.15)` — this *partially compresses* bright highlights via Reinhard, which may reduce but not eliminate the circular artifacts.
- `clamp_chroma_hsv` only targets saturation, not brightness — bright white spots pass through unclamped.

**Finding:** The enhancer is not the cause, but its colour protection pipeline does *not* clamp luminance blowout, only chrominance. This is a gap worth noting.

---

### ✅ Stage 10 — Discriminator (`style_discriminator.py`)

- **Status:** Reports `accepted=True`, `clip_pct=0.00`, `artifact_score=1.0`.
- The discriminator does not catch luminance-domain artifacts because its `_artifact_penalty` only checks saturation clipping (`saturation_p95`) and pixel-value clipping (`<= 2 or >= 253`).
- The circular white spots may not saturate to 255 — they can be sub-clipping (e.g. 220–240 range) and still be perceptually very visible, but invisible to the discriminator's scoring functions.

**Finding:** The discriminator has a blind spot for sub-clipping local brightness artifacts. It would not trigger a retry even when the output is visually damaged.

---

## Root Cause Summary Table

| # | Bug | Location | Severity | Type |
|---|-----|----------|----------|------|
| 1 | `mask_tree=None` passed into tile executor, causing all mask-targeted nodes to apply globally to every tile | `pipeline.py:249–254` | 🔴 Critical | Architecture flaw |
| 2 | Feather ramp starts at `0.1` not `0.0`, creating non-zero weight floor at tile edges, causing brightness amplification at seams | `tile_processor.py:68` | 🔴 Critical | Algorithm bug |
| 3 | `color_grade` grain noise seeded with fixed seed 42 per-tile, producing discontinuous grain patterns at tile boundaries | `color_node.py:57` | 🟡 High | Runtime reproducibility bug |
| 4 | `blend_with_mask` returns `edited` directly when `mask=None`, bypassing alpha compositing — magnifying effect of #1 | `mask_utils.py:35–36` | 🟡 High | Architecture flaw |
| 5 | Discriminator does not detect sub-clipping luminance spikes (bright spots below 255) — retry loop fails to self-correct | `style_discriminator.py:106–111` | 🟠 Medium | Missing coverage |
| 6 | Enhancer `_color_safe_finish` tone-maps but does not clamp local luminance peaks; `detailEnhance` not used but gap exists | `enhancer/pipeline.py:66–75` | 🟠 Medium | Missing protection |

---

## Where the Artifact First Appears

The artifact is **introduced at Stage 3: Tile Mode Execution** — specifically inside `_execute_tile_mode` when the `mask_tree` is set to `None`. The `face_brightness` node (or any other masked node) then applies a brightening effect to the entire tile. After tile compositing with the flawed feather ramp (Stage 4), that over-brightening accumulates at tile junctions as visible circular halos.

The enhancer (Stage 9) does not remove these because its luminance protection is limited to Reinhard tone-mapping, which compresses the curve non-linearly but does not eliminate already-accumulated bright zones.

---

## Recommended Fixes

### Fix 1 — Pass mask tree into tile executor (Critical)

**File:** `image_editor_ai/core/pipeline.py`  
**Lines:** 248–257

```python
# BEFORE (broken)
tile_fn = lambda patch: self.graph_executor.execute(
    graph_spec=graph_spec,
    image=patch,
    mask_tree=None,   # ← strips masks
    ...
).image

# AFTER (correct)
# Option A: Pass cropped masks into each tile
# Option B: Only tile nodes with target=="global", run mask nodes on full image separately
```

**Recommended approach (Option B):**  
Split the graph spec into `global_stages` and `masked_stages`. Run `masked_stages` once on the full image. Run `global_stages` through the tile processor. Merge results.

---

### Fix 2 — Fix feather ramp floor (Critical)

**File:** `image_editor_ai/processing/tile_processor.py`  
**Line 68:**

```python
# BEFORE (causes bright seams)
ramp = np.linspace(0.1, 1.0, edge, dtype=np.float32)

# AFTER (correct cosine taper)
ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
# or a smoother cosine:
# ramp = (1 - np.cos(np.linspace(0, np.pi, edge))) / 2
```

---

### Fix 3 — Make grain noise global-image-consistent (High)

**File:** `image_editor_ai/nodes/color_node.py`  
**Lines 56–58:**

Grain noise must either (a) be generated from the original image size and sliced per-tile, or (b) incorporate a tile-position offset into the RNG seed so adjacent tiles have correlated grain.

```python
# AFTER: incorporate position into seed
# (tile_x, tile_y) would need to be threaded through NodeContext)
tile_offset = int(context.parameters.get("tile_seed_offset", 0))
noise = np.random.default_rng(42 + tile_offset).normal(...)
```

Or, better: generate grain at the global stage only (not inside tile_fn).

---

### Fix 4 — Guard `blend_with_mask` against None-mask global overwrite (High)

**File:** `image_editor_ai/utils/mask_utils.py`  
**Lines 35–36:**

When `mask=None`, the current implementation returns `edited` completely, overwriting the base. A safer default would be to check node context intent:

```python
# AFTER: safe fallback when mask=None should mean "no-op" not "apply globally"
if mask is None:
    return base   # ← conservative: no mask = no effect
```

This is a semantic choice — document clearly which callers expect `None` to mean "apply globally" vs. "no-op".

---

### Fix 5 — Improve discriminator luminance artifact detection (Medium)

**File:** `image_editor_ai/discriminator/style_discriminator.py`

Add a local-contrast spike detector in `_artifact_penalty`:

```python
def _detect_local_bright_spots(self, image: np.ndarray) -> float:
    """Detect circular bright spot artifacts via local variance."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_mean = cv2.GaussianBlur(gray, (31, 31), 0)
    deviation = gray - local_mean
    bright_spots = float((deviation > 40).mean())  # fraction of pixels that are locally 40 DN above surroundings
    return float(np.clip(1.0 - bright_spots * 20.0, 0.0, 1.0))
```

---

### Fix 6 — Add luminance clamp in enhancer (Medium)

**File:** `image_editor_ai/enhancer/pipeline.py`

After `_color_safe_finish`, apply a luminance ceiling:

```python
def _luminance_clamp(self, image: np.ndarray, max_luminance: float = 0.92) -> np.ndarray:
    """Prevent blown-out local highlights without affecting overall brightness."""
    lin = srgb_to_linear(image)
    lum = 0.2126 * lin[:,:,0] + 0.7152 * lin[:,:,1] + 0.0722 * lin[:,:,2]
    scale = np.where(lum > max_luminance, max_luminance / np.maximum(lum, 1e-6), 1.0)
    clamped = np.clip(lin * scale[:,:,None], 0.0, 1.0)
    return linear_to_srgb(clamped)
```

---

## Architectural Recommendation

The fundamental design flaw is that **tile processing and mask-based editing are architecturally incompatible** in the current implementation. The tile processor was designed for global filters (denoise, sharpen), but the pipeline routes the entire graph — including mask-targeted nodes — through it when tile mode is active.

**Recommended architecture change:**

```
Full image → Segmentation → Mask Tree
           ↓
Masked-target nodes → Applied to full image with correct masks
           ↓
Global-target nodes → Applied via tile processor (with feather fix)
           ↓
Merge → Enhancer → Discriminator
```

This cleanly separates the two concerns and avoids the mask-stripping problem entirely.

---

## Files Requiring Changes

| File | Change Type | Priority |
|------|-------------|----------|
| `image_editor_ai/core/pipeline.py` | Architecture refactor | 🔴 Critical |
| `image_editor_ai/processing/tile_processor.py` | Algorithm fix (ramp floor) | 🔴 Critical |
| `image_editor_ai/nodes/color_node.py` | Tile-aware RNG seeding | 🟡 High |
| `image_editor_ai/utils/mask_utils.py` | Semantic clarification of None-mask | 🟡 High |
| `image_editor_ai/discriminator/style_discriminator.py` | Local bright-spot detection | 🟠 Medium |
| `image_editor_ai/enhancer/pipeline.py` | Luminance ceiling clamp | 🟠 Medium |

---

*End of report. No code has been patched. All findings are based on static code analysis and execution report forensics.*
