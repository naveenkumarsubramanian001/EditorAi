from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from image_editor_ai.core.types import GraphSpec, GraphStage, OperationSpec


@dataclass
class ImageQualityConfig:
    blur_threshold: float = 80.0
    noise_threshold: float = 18.0
    blockiness_threshold: float = 16.0
    dynamic_range_threshold: float = 40.0


@dataclass
class ImageQualityReport:
    blur_score: float
    noise_level: float
    compression_artifacts: float
    dynamic_range: float
    poor_quality: bool
    recommended_nodes: list[str] = field(default_factory=list)
    status_codes: list[str] = field(default_factory=list)


class ImageQualityAssessor:
    def __init__(self, config: ImageQualityConfig | None = None) -> None:
        self.config = config or ImageQualityConfig()

    def assess(self, image: np.ndarray) -> ImageQualityReport:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        den = cv2.GaussianBlur(gray, (5, 5), 0)
        noise_level = float(np.std(gray.astype(np.float32) - den.astype(np.float32)))
        compression = self._blockiness(gray)
        p5, p95 = np.percentile(gray, [5, 95])
        dynamic_range = float(p95 - p5)

        nodes: list[str] = []
        status: list[str] = []
        if blur_score < self.config.blur_threshold:
            nodes.append("deblur")
            status.append("BLUR_HIGH")
        if noise_level > self.config.noise_threshold:
            nodes.append("denoise")
            status.append("NOISE_HIGH")
        if compression > self.config.blockiness_threshold:
            nodes.append("deblur")
            status.append("COMPRESSION_ARTIFACTS")
        if dynamic_range < self.config.dynamic_range_threshold:
            nodes.append("super_resolution")
            status.append("DYNAMIC_RANGE_LOW")

        dedup_nodes = []
        for n in nodes:
            if n not in dedup_nodes:
                dedup_nodes.append(n)

        return ImageQualityReport(
            blur_score=blur_score,
            noise_level=noise_level,
            compression_artifacts=compression,
            dynamic_range=dynamic_range,
            poor_quality=len(dedup_nodes) > 0,
            recommended_nodes=dedup_nodes,
            status_codes=status,
        )

    def inject_restoration_nodes(self, graph_spec: GraphSpec, quality_report: ImageQualityReport) -> GraphSpec:
        if not quality_report.recommended_nodes:
            return graph_spec

        restoration_ops = [OperationSpec(node=node, target="global", parameters={}) for node in quality_report.recommended_nodes]
        first_stage = GraphStage(mode="serial", operations=restoration_ops)
        existing = [first_stage]
        existing.extend(graph_spec.stages)
        graph_spec.stages = existing
        graph_spec.metadata.setdefault("quality_guard", {})
        graph_spec.metadata["quality_guard"] = {
            "poor_quality": quality_report.poor_quality,
            "status_codes": quality_report.status_codes,
            "recommended_nodes": quality_report.recommended_nodes,
        }
        return graph_spec

    def _blockiness(self, gray: np.ndarray) -> float:
        gray = gray.astype(np.float32)
        if gray.shape[0] < 16 or gray.shape[1] < 16:
            return 0.0
        v_a = gray[:, 8::8]
        v_b = gray[:, 7::8]
        n_v = min(v_a.shape[1], v_b.shape[1])
        if n_v == 0:
            v_edges = 0.0
        else:
            v_edges = float(np.abs(v_a[:, :n_v] - v_b[:, :n_v]).mean())

        h_a = gray[8::8, :]
        h_b = gray[7::8, :]
        n_h = min(h_a.shape[0], h_b.shape[0])
        if n_h == 0:
            h_edges = 0.0
        else:
            h_edges = float(np.abs(h_a[:n_h, :] - h_b[:n_h, :]).mean())
        return float((v_edges + h_edges) * 0.5)
