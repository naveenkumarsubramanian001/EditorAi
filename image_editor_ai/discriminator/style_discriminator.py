from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from image_editor_ai.core.types import QualityReport
from image_editor_ai.models import get_model_registry
from image_editor_ai.utils.image_metrics import compute_image_metrics


@dataclass
class DiscriminatorConfig:
    threshold: float = 0.55
    clipping_threshold_pct: float = 4.0
    saturation_threshold: float = 82.0
    clip_model_name: str = "openai/clip-vit-base-patch32"
    lpips_model_name: str = "alex"
    max_hue_shift: float = 14.0
    max_perceptual_drift: float = 0.45


class StyleDiscriminator:
    """Stub for CLIP/aesthetic/artifact quality checks."""

    def __init__(self, config: DiscriminatorConfig | None = None) -> None:
        self.config = config or DiscriminatorConfig()
        self._registry = get_model_registry()

    def evaluate(self, image: np.ndarray, prompt: str, reference_image: np.ndarray | None = None) -> QualityReport:
        metrics = compute_image_metrics(image, reference_image)
        prompt_alignment = self._clip_prompt_alignment(image, prompt)
        aesthetic_score = self._aesthetic_score(metrics)
        artifact_penalty = self._artifact_penalty(metrics, image)
        saturation_clipping = self._saturation_clipping_score(metrics)
        histogram_stability = self._histogram_stability(reference_image, image)
        lpips_similarity = self._lpips_similarity(reference_image, image)
        perceptual_drift = float(np.clip(1.0 - lpips_similarity, 0.0, 1.0))
        hue_safety = self._hue_shift_safety(metrics.hue_hist_shift)
        drift_safety = self._drift_safety(perceptual_drift)
        score = (
            0.35 * prompt_alignment
            + 0.25 * aesthetic_score
            + 0.2 * artifact_penalty
            + 0.1 * saturation_clipping
            + 0.1 * histogram_stability
        )
        score = score * (0.5 + 0.25 * hue_safety + 0.25 * drift_safety)
        score = float(np.clip(score, 0.0, 1.0))

        return QualityReport(
            score=score,
            prompt_alignment=prompt_alignment,
            artifact_score=artifact_penalty,
            style_score=aesthetic_score,
            accepted=score >= self.config.threshold,
            notes=f"clip_pct={metrics.clipping_pct:.2f}, sat_mean={metrics.saturation_mean:.2f}, sat_p95={metrics.saturation_p95:.2f}",
            saturation_clip_pct=metrics.clipping_pct,
            saturation_mean=metrics.saturation_mean,
            saturation_p95=metrics.saturation_p95,
            color_stability=histogram_stability,
            clip_similarity=prompt_alignment,
            lpips_similarity=lpips_similarity,
            histogram_stability=histogram_stability,
            hue_shift=metrics.hue_hist_shift,
            perceptual_drift=perceptual_drift,
            artifact_detection_score=self._detect_local_bright_spots(image),
        )

    def _clip_prompt_alignment(self, image: np.ndarray, prompt: str) -> float:
        try:
            import torch

            model, processor = self._registry.get_clip()
            inputs = processor(text=[prompt], images=image, return_tensors="pt", padding=True)
            device = self._registry.device()
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
            score = outputs.logits_per_image.softmax(dim=1)[0, 0].detach().cpu().item()
            return float(np.clip(score, 0.0, 1.0))
        except Exception:
            if not self._registry.loader.dev_mode():
                raise
            return self._prompt_alignment(prompt, image)
        finally:
            self._registry.clear_mps_cache()

    def _prompt_alignment(self, prompt: str, image: np.ndarray) -> float:
        prompt_l = prompt.lower()
        score = 0.45
        if any(word in prompt_l for word in ("vintage", "warm", "instagram")):
            score += 0.12
        if any(word in prompt_l for word in ("bright", "vibrant", "color")):
            score += 0.08
        if image.mean() / 255.0 > 0.55:
            score += 0.03
        return float(np.clip(score, 0.0, 1.0))

    def _aesthetic_score(self, metrics) -> float:
        brightness_term = 1.0 - abs(metrics.brightness_mean - 0.52)
        saturation_term = 1.0 - abs(metrics.saturation_mean / 255.0 - 0.42)
        return float(np.clip(0.55 * brightness_term + 0.45 * saturation_term, 0.0, 1.0))

    def _artifact_penalty(self, metrics, image: np.ndarray) -> float:
        clip_pen = np.clip(1.0 - (metrics.clipping_pct / max(self.config.clipping_threshold_pct, 1e-6)), 0.0, 1.0)
        sat_pen = np.clip(1.0 - max(0.0, (metrics.saturation_p95 - self.config.saturation_threshold) / 100.0), 0.0, 1.0)
        artifact = 0.5 * clip_pen + 0.5 * sat_pen
        artifact *= self._histogram_stability(None, image)
        artifact *= self._detect_local_bright_spots(image)
        return float(np.clip(artifact, 0.0, 1.0))

    def _detect_local_bright_spots(self, image: np.ndarray) -> float:
        """Detect circular bright spot artifacts via local variance."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        local_mean = cv2.GaussianBlur(gray, (31, 31), 0)
        deviation = gray - local_mean
        bright_spots = float((deviation > 40).mean())  # fraction of pixels that are locally 40 DN above surroundings
        return float(np.clip(1.0 - bright_spots * 20.0, 0.0, 1.0))

    def _saturation_clipping_score(self, metrics) -> float:
        return float(np.clip(1.0 - metrics.clipping_pct / max(self.config.clipping_threshold_pct, 1e-6), 0.0, 1.0))

    def _hue_shift_safety(self, hue_shift: float) -> float:
        return float(np.clip(1.0 - max(0.0, hue_shift - self.config.max_hue_shift) / 40.0, 0.0, 1.0))

    def _drift_safety(self, drift: float) -> float:
        return float(np.clip(1.0 - max(0.0, drift - self.config.max_perceptual_drift) / 0.5, 0.0, 1.0))

    def _histogram_stability(self, reference_image: np.ndarray | None, image: np.ndarray) -> float:
        if reference_image is None:
            return 1.0
        ref_hist = self._rgb_histogram(reference_image)
        img_hist = self._rgb_histogram(image)
        diff = float(np.abs(ref_hist - img_hist).mean())
        return float(np.clip(1.0 - diff / 0.08, 0.0, 1.0))

    def _rgb_histogram(self, image: np.ndarray) -> np.ndarray:
        hist = []
        for idx in range(3):
            channel_hist = cv2.calcHist([image], [idx], None, [32], [0, 256]).flatten()
            channel_hist = channel_hist / max(channel_hist.sum(), 1.0)
            hist.append(channel_hist)
        return np.concatenate(hist)

    def _lpips_similarity(self, reference_image: np.ndarray | None, image: np.ndarray) -> float:
        if reference_image is None:
            return 0.0

        try:
            import torch

            loss_fn = self._registry.get_lpips()
            device = self._registry.device()
            img1 = torch.from_numpy(reference_image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) * 2 - 1
            img2 = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0) * 2 - 1
            img1 = img1.to(device)
            img2 = img2.to(device)
            with torch.no_grad():
                dist = loss_fn(img1, img2).item()
            return float(np.clip(1.0 - dist, 0.0, 1.0))
        except Exception:
            if not self._registry.loader.dev_mode():
                raise
            diff = np.mean(np.abs(image.astype(np.float32) - reference_image.astype(np.float32))) / 255.0
            return float(np.clip(1.0 - diff, 0.0, 1.0))
        finally:
            self._registry.clear_mps_cache()
