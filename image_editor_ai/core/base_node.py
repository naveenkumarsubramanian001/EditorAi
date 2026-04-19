from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class NodeContext:
    node_name: str
    target_label: str
    parameters: Dict[str, Any] = field(default_factory=dict)


class BaseNode(ABC):
    """Base contract for all editor nodes."""

    def __init__(self, node_name: str):
        self.node_name = node_name

    @abstractmethod
    def process(
        self,
        image: np.ndarray,
        target_mask: Optional[np.ndarray],
        context: NodeContext,
    ) -> np.ndarray:
        """Apply the node transformation and return updated image."""

        raise NotImplementedError
