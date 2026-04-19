from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class MaskNode:
    label: str
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    confidence: float = 1.0


class MaskTree:
    def __init__(self) -> None:
        self.nodes: Dict[str, MaskNode] = {}
        self.root_label: Optional[str] = None

    def add_node(self, node: MaskNode) -> None:
        self.nodes[node.label] = node
        if node.parent is None:
            self.root_label = node.label
        elif node.parent in self.nodes:
            self.nodes[node.parent].children.append(node.label)

    def get_mask(self, label: str) -> Optional[np.ndarray]:
        if label == "global":
            if self.root_label and self.root_label in self.nodes:
                return self.nodes[self.root_label].mask
            return None
        node = self.nodes.get(label)
        return node.mask if node else None

    def has_label(self, label: str) -> bool:
        return label in self.nodes

    def to_dict(self) -> dict:
        return {
            "root": self.root_label,
            "nodes": {
                label: {
                    "parent": node.parent,
                    "children": node.children,
                    "bbox": node.bbox,
                    "confidence": node.confidence,
                }
                for label, node in self.nodes.items()
            },
        }

    def get_confidence(self, label: str) -> float:
        node = self.nodes.get(label)
        return float(node.confidence) if node else 0.0
