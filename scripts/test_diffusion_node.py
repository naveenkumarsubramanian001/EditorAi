from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
	sys.path.insert(0, str(ROOT))

# Ensure pytest doesn't treat this smoke script as a test module.
__test__ = False

from image_editor_ai.core.base_node import NodeContext
from image_editor_ai.nodes.diffusion import SDXLInpaintNode
from image_editor_ai.utils.image_utils import load_image, save_image


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Smoke-test SDXL inpaint node")
	parser.add_argument("--image_path", default="istockphoto-1395144844-612x612.jpg", help="Input image")
	parser.add_argument("--prompt", default="replace center object with a subtle vintage poster texture", help="Inpaint prompt")
	parser.add_argument("--output", default="outputs/test_sdxl_inpaint.png", help="Output image path")
	return parser.parse_args()


def build_synthetic_mask(image: np.ndarray) -> np.ndarray:
	h, w = image.shape[:2]
	mask = np.zeros((h, w), dtype=np.uint8)
	cx, cy = w // 2, h // 2
	rw, rh = int(w * 0.35), int(h * 0.35)
	cv2.ellipse(mask, (cx, cy), (rw // 2, rh // 2), 0, 0, 360, 255, -1)
	return mask


def main() -> None:
	args = parse_args()
	image = load_image(args.image_path)
	mask = build_synthetic_mask(image)

	node = SDXLInpaintNode("sdxl_inpaint_node")
	context = NodeContext(
		node_name="sdxl_inpaint_node",
		target_label="subject",
		parameters={
			"prompt": args.prompt,
			"steps": 15,
			"guidance_scale": 5.0,
			"strength": 0.8,
			"negative_prompt": "oversaturated, artifacts, noisy, blurry",
		},
	)

	output = node.process(image=image, target_mask=mask, context=context)
	output_path = Path(args.output)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	save_image(output, str(output_path))
	print(f"Saved: {output_path}")


if __name__ == "__main__":
	main()
