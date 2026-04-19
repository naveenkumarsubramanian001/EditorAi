from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
import hashlib
from typing import Dict, Optional

import cv2
import numpy as np

from image_editor_ai.core.base_node import NodeContext
from image_editor_ai.core.node_registry import NodeRegistry
from image_editor_ai.core.types import GraphSpec, OperationSpec
from image_editor_ai.safety.execution_guard import ExecutionGuard
from image_editor_ai.segmentation.mask_tree import MaskTree
from image_editor_ai.utils.logger import get_logger


@dataclass
class GraphExecutionResult:
    image: np.ndarray
    intermediate: Dict[str, np.ndarray]
    metrics: Dict[str, float] | None = None


class NodeGraphExecutor:
    """Executes graph stages in serial or parallel modes."""

    def __init__(self, registry: NodeRegistry, max_workers: int = 4) -> None:
        self.registry = registry
        self.max_workers = max_workers
        self.logger = get_logger("node_graph")
        self._cache: Dict[str, np.ndarray] = {}
        self.confidence_threshold = 0.55
        self.small_mask_area_ratio = 0.003
        self.execution_guard = ExecutionGuard(registry)

    def execute(
        self,
        graph_spec: GraphSpec,
        image: np.ndarray,
        mask_tree: Optional[MaskTree] = None,
        collect_intermediate: bool = False,
    ) -> GraphExecutionResult:
        current = image.copy()
        intermediate: Dict[str, np.ndarray] = {}
        cache = self._cache
        metrics: Dict[str, float] = {"skipped_nodes": 0.0, "cache_hits": 0.0}

        for stage_idx, stage in enumerate(graph_spec.stages):
            stage_start = time.perf_counter()
            if stage.mode == "serial":
                for op in stage.operations:
                    op_start = time.perf_counter()
                    current, skipped, cache_hit = self._run_operation(op, current, mask_tree, cache)
                    metrics["skipped_nodes"] += float(skipped)
                    metrics["cache_hits"] += float(cache_hit)
                    metrics[f"node_ms_{op.node}"] = (time.perf_counter() - op_start) * 1000.0
                    if self.registry.category(op.node) == "diffusion_edit_nodes":
                        metrics["diffusion_node_execution_time_ms"] = metrics.get("diffusion_node_execution_time_ms", 0.0) + metrics[f"node_ms_{op.node}"]
                    self.logger.info(
                        "node executed stage=%d mode=serial node=%s target=%s elapsed_ms=%.2f",
                        stage_idx,
                        op.node,
                        op.target,
                        (time.perf_counter() - op_start) * 1000.0,
                    )
                    if collect_intermediate:
                        intermediate[f"stage{stage_idx}_{op.node}"] = current.copy()
            else:
                current = self._run_parallel_stage(stage.operations, current, mask_tree)
                if collect_intermediate:
                    intermediate[f"stage{stage_idx}_parallel"] = current.copy()
            self.logger.info(
                "stage completed idx=%d mode=%s elapsed_ms=%.2f",
                stage_idx,
                stage.mode,
                (time.perf_counter() - stage_start) * 1000.0,
            )

        return GraphExecutionResult(image=current, intermediate=intermediate, metrics=metrics)

    def _run_operation(
        self,
        op: OperationSpec,
        image: np.ndarray,
        mask_tree: Optional[MaskTree],
        cache: Dict[str, np.ndarray],
    ) -> tuple[np.ndarray, int, int]:
        if mask_tree is not None and op.target != "global" and not mask_tree.has_label(op.target):
            self.logger.info("node skipped missing-mask node=%s target=%s", op.node, op.target)
            return image, 1, 0

        if mask_tree is not None and op.target != "global":
            confidence = mask_tree.get_confidence(op.target)
            if confidence < self.confidence_threshold:
                self.logger.info("node skipped low-confidence node=%s target=%s confidence=%.2f", op.node, op.target, confidence)
                return image, 1, 0

        cache_key = self._cache_key(op, image, mask_tree)
        if cache_key in cache:
            return cache[cache_key].copy(), 0, 1

        target_mask = mask_tree.get_mask(op.target) if mask_tree else None
        if target_mask is not None:
            target_mask = self._small_mask_protection(target_mask, image.shape)
            if target_mask is None:
                self.logger.info("node skipped tiny-mask node=%s target=%s", op.node, op.target)
                return image, 1, 0

        context = NodeContext(node_name=op.node, target_label=op.target, parameters=op.parameters)
        result, exec_status = self.execution_guard.run_node(
            node_name=op.node,
            image=image,
            target_mask=target_mask,
            context=context,
        )
        if exec_status != "OK":
            self.logger.info("node execution guard status node=%s target=%s status=%s", op.node, op.target, exec_status)
        cache[cache_key] = result.copy()
        return result, 0, 0

    def _small_mask_protection(self, mask: np.ndarray, image_shape: tuple[int, ...]) -> np.ndarray | None:
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        area_ratio = float((mask > 0).mean())
        if area_ratio >= self.small_mask_area_ratio:
            return mask

        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        dilated_ratio = float((dilated > 0).mean())
        if dilated_ratio < self.small_mask_area_ratio * 0.8:
            return None
        return dilated

    def _run_parallel_stage(
        self,
        operations: list[OperationSpec],
        image: np.ndarray,
        mask_tree: Optional[MaskTree],
    ) -> np.ndarray:
        if any(self.registry.category(op.node) == "diffusion_edit_nodes" for op in operations):
            composed = image.copy()
            cache = self._cache
            for op in operations:
                composed, _, _ = self._run_operation(op, composed, mask_tree, cache)
            return composed

        # Nodes in parallel run on a shared source image and are alpha-composited.
        base = image.copy()
        cache = self._cache

        def worker(op: OperationSpec) -> tuple[OperationSpec, np.ndarray, Optional[np.ndarray]]:
            edited, skipped, _ = self._run_operation(op, base.copy(), mask_tree, cache)
            mask = mask_tree.get_mask(op.target) if mask_tree else None
            if skipped:
                return op, base.copy(), None
            return op, edited, mask

        results: list[tuple[OperationSpec, np.ndarray, Optional[np.ndarray]]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for item in pool.map(worker, operations):
                results.append(item)

        composed = base
        for _, edited, mask in results:
            if mask is None:
                continue
            if mask.ndim == 2:
                mask_3 = np.repeat(mask[:, :, None], 3, axis=2)
            else:
                mask_3 = mask
            alpha = (mask_3 > 0).astype(np.float32)
            composed = (alpha * edited + (1 - alpha) * composed).astype(np.uint8)

        return composed

    def _cache_key(self, op: OperationSpec, image: np.ndarray, mask_tree: Optional[MaskTree]) -> str:
        digest = hashlib.sha1()
        digest.update(op.node.encode("utf-8"))
        digest.update(op.target.encode("utf-8"))
        digest.update(repr(sorted(op.parameters.items())).encode("utf-8"))
        digest.update(image[::8, ::8].tobytes())
        mask = mask_tree.get_mask(op.target) if mask_tree is not None else None
        if mask is not None:
            digest.update(mask[::8, ::8].tobytes())
        return digest.hexdigest()
