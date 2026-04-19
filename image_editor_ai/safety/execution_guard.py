from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from image_editor_ai.core.base_node import NodeContext


@dataclass
class ExecutionGuardConfig:
    retry_once: bool = True


class ExecutionGuard:
    def __init__(self, registry, config: ExecutionGuardConfig | None = None) -> None:
        self.registry = registry
        self.config = config or ExecutionGuardConfig()

    def run_node(self, node_name: str, image: np.ndarray, target_mask: np.ndarray | None, context: NodeContext) -> tuple[np.ndarray, str]:
        node = self.registry.create(node_name)
        try:
            return node.process(image=image, target_mask=target_mask, context=context), "OK"
        except Exception:
            if self.config.retry_once:
                try:
                    node = self.registry.create(node_name)
                    return node.process(image=image, target_mask=target_mask, context=context), "RETRY_OK"
                except Exception:
                    pass

            fallback = self._fallback_node(node_name)
            if fallback is not None and self.registry.has(fallback):
                try:
                    fnode = self.registry.create(fallback)
                    fctx = NodeContext(node_name=fallback, target_label=context.target_label, parameters=dict(context.parameters))
                    return fnode.process(image=image, target_mask=target_mask, context=fctx), f"FALLBACK:{fallback}"
                except Exception:
                    return image, "SKIPPED"

            return image, "SKIPPED"

    def _fallback_node(self, node_name: str) -> str | None:
        if "diffusion" in node_name or "controlnet" in node_name or "replace" in node_name:
            return "color_grade"
        if "deblur" in node_name:
            return "denoise"
        return None
