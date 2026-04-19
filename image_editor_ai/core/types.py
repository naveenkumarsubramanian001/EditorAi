from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


ExecutionMode = Literal["serial", "parallel"]


@dataclass
class OperationSpec:
    node: str
    target: str = "global"
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphStage:
    mode: ExecutionMode
    operations: List[OperationSpec]


@dataclass
class GraphSpec:
    stages: List[GraphStage]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityReport:
    score: float
    prompt_alignment: float
    artifact_score: float
    style_score: float
    accepted: bool
    notes: Optional[str] = None
    saturation_clip_pct: float = 0.0
    saturation_mean: float = 0.0
    saturation_p95: float = 0.0
    color_stability: float = 0.0
    clip_similarity: float = 0.0
    lpips_similarity: float = 0.0
    histogram_stability: float = 0.0
    hue_shift: float = 0.0
    perceptual_drift: float = 0.0
    artifact_detection_score: float = 1.0
