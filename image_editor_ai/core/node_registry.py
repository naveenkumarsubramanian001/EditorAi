from __future__ import annotations

from typing import Dict, Type

from image_editor_ai.core.base_node import BaseNode


class NodeRegistry:
    def __init__(self) -> None:
        self._registry: Dict[str, Type[BaseNode]] = {}
        self._categories: Dict[str, str] = {}

    def register(self, node_name: str, node_cls: Type[BaseNode], category: str = "classical_filters") -> None:
        self._registry[node_name] = node_cls
        self._categories[node_name] = category

    def create(self, node_name: str) -> BaseNode:
        if node_name not in self._registry:
            raise KeyError(f"Node '{node_name}' is not registered")
        return self._registry[node_name](node_name=node_name)

    def has(self, node_name: str) -> bool:
        return node_name in self._registry

    def list_nodes(self) -> list[str]:
        return sorted(self._registry.keys())

    def category(self, node_name: str) -> str:
        return self._categories.get(node_name, "classical_filters")

    def list_by_category(self, category: str) -> list[str]:
        return sorted([name for name, cat in self._categories.items() if cat == category])
