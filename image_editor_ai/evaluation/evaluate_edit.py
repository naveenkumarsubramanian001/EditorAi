from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import cv2
import numpy as np

from image_editor_ai.discriminator.style_discriminator import DiscriminatorConfig, StyleDiscriminator
from image_editor_ai.utils.image_metrics import compute_image_metrics
from image_editor_ai.utils.image_utils import load_image, save_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate edited image quality")
    parser.add_argument("--input_image", required=True)
    parser.add_argument("--edited_image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output_dir", default="evaluation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    input_image = load_image(args.input_image)
    edited_image = load_image(args.edited_image)
    discriminator = StyleDiscriminator(DiscriminatorConfig())
    report = discriminator.evaluate(edited_image, args.prompt, reference_image=input_image)

    input_metrics = compute_image_metrics(input_image)
    edited_metrics = compute_image_metrics(edited_image, input_image)

    result = {
        "prompt": args.prompt,
        "discriminator": asdict(report),
        "input_metrics": asdict(input_metrics),
        "edited_metrics": asdict(edited_metrics),
        "deltas": {
            "brightness_drift": edited_metrics.brightness_mean - input_metrics.brightness_mean,
            "saturation_drift": edited_metrics.saturation_mean - input_metrics.saturation_mean,
            "clipping_delta": edited_metrics.clipping_pct - input_metrics.clipping_pct,
            "histogram_difference": abs(edited_metrics.hue_hist_shift - input_metrics.hue_hist_shift),
        },
    }

    report_path = os.path.join(args.output_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    plot_path = os.path.join(args.output_dir, "evaluation_comparison.png")
    _save_comparison_plot(input_image, edited_image, plot_path)
    print(f"Saved: {report_path}")
    print(f"Saved: {plot_path}")


def _save_comparison_plot(input_image: np.ndarray, edited_image: np.ndarray, output_path: str) -> None:
    h = max(input_image.shape[0], edited_image.shape[0])
    w = input_image.shape[1] + edited_image.shape[1]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[: input_image.shape[0], : input_image.shape[1]] = input_image
    canvas[: edited_image.shape[0], input_image.shape[1] : input_image.shape[1] + edited_image.shape[1]] = edited_image

    bar = np.zeros((220, w, 3), dtype=np.uint8)
    metrics = [
        ("brightness", float(input_image.mean()), float(edited_image.mean())),
        ("saturation", float(cv2.cvtColor(input_image, cv2.COLOR_RGB2HSV)[:, :, 1].mean()), float(cv2.cvtColor(edited_image, cv2.COLOR_RGB2HSV)[:, :, 1].mean())),
    ]
    for i, (_, a, b) in enumerate(metrics):
        x0 = 40 + i * 220
        cv2.rectangle(bar, (x0, 160 - int(a / 255.0 * 120)), (x0 + 40, 160), (80, 180, 255), -1)
        cv2.rectangle(bar, (x0 + 60, 160 - int(b / 255.0 * 120)), (x0 + 100, 160), (120, 255, 120), -1)
        cv2.putText(bar, metrics[i][0], (x0, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    combined = np.vstack([canvas, bar])
    save_image(combined, output_path)


if __name__ == "__main__":
    main()
