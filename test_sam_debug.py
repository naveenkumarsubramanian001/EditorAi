#!/usr/bin/env python3
"""Quick test to debug SAM2 segmentation."""
import sys
import numpy as np
import cv2
from pathlib import Path

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

from image_editor_ai.models import get_model_registry
from image_editor_ai.utils.image_utils import load_image

def test_sam_segmentation():
    # Load image
    img_path = "photo-1653070201346-32c31149e14d.avif"
    print(f"[1] Loading image: {img_path}")
    image = load_image(img_path)
    print(f"[2] Image shape: {image.shape}")
    
    # Get SAM2
    registry = get_model_registry()
    print("[3] Loading SAM2...")
    sam2 = registry.get_sam()
    print(f"[4] SAM2 loaded: {type(sam2)}")
    
    # Try segmentation with downscaling
    original_h, original_w = image.shape[:2]
    max_side = 1024
    scale = min(1.0, max_side / float(max(original_h, original_w)))
    
    if scale < 1.0:
        resized_w = max(1, int(round(original_w * scale)))
        resized_h = max(1, int(round(original_h * scale)))
        print(f"[5] Downscaling {original_w}x{original_h} → {resized_w}x{resized_h}")
        inference_image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    else:
        inference_image = image
        print("[5] No downscaling needed")
    
    print("[6] Running SAM2 inference...")
    from PIL import Image
    try:
        out = sam2(Image.fromarray(inference_image))
        print(f"[7] SAM2 output type: {type(out)}")
        if isinstance(out, dict):
            masks = out.get("masks", [])
            print(f"[8] Found {len(masks)} masks (dict mode)")
        elif isinstance(out, list):
            if out and isinstance(out[0], dict) and "masks" in out[0]:
                masks = out[0].get("masks", [])
                print(f"[8] Found {len(masks)} masks (list[dict] mode)")
            else:
                masks = out
                print(f"[8] Got {len(masks)} items (list mode)")
        else:
            print(f"[8] Unexpected output type: {type(out)}")
            masks = []
        
        if masks:
            print(f"[9] Sample mask shape: {np.array(masks[0]).shape if hasattr(masks[0], 'shape') else 'unknown'}")
        print("[10] ✓ SAM2 test completed successfully")
    except Exception as e:
        print(f"[ERROR] SAM2 inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    registry.clear_mps_cache()
    return True

if __name__ == "__main__":
    success = test_sam_segmentation()
    sys.exit(0 if success else 1)
