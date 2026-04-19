from __future__ import annotations

from image_editor_ai.nodes.diffusion.base import DiffusionEditConfig
from image_editor_ai.nodes.diffusion.sdxl_inpaint_node import SDXLInpaintNode


class DiffusionStyleNode(SDXLInpaintNode):
    def __init__(self, node_name: str, config: DiffusionEditConfig | None = None) -> None:
        super().__init__(node_name=node_name, config=config)


class ObjectReplaceNode(SDXLInpaintNode):
    def __init__(self, node_name: str, config: DiffusionEditConfig | None = None) -> None:
        super().__init__(node_name=node_name, config=config)


class TextureChangeNode(SDXLInpaintNode):
    def __init__(self, node_name: str, config: DiffusionEditConfig | None = None) -> None:
        super().__init__(node_name=node_name, config=config)


class BackgroundGenerationNode(SDXLInpaintNode):
    def __init__(self, node_name: str, config: DiffusionEditConfig | None = None) -> None:
        super().__init__(node_name=node_name, config=config)
