from __future__ import annotations

import argparse
import os
from datetime import datetime

from image_editor_ai.core.node_registry import NodeRegistry
from image_editor_ai.core.pipeline import ImageEditorPipeline
from image_editor_ai.discriminator.style_discriminator import DiscriminatorConfig, StyleDiscriminator
from image_editor_ai.enhancer.real_esrgan_enhancer import EnhancerConfig, RealESRGANEnhancer
from image_editor_ai.nodes.beauty_node import FaceBrightnessNode, SkinSmoothingNode
from image_editor_ai.nodes.blur_node import BackgroundBlurNode
from image_editor_ai.nodes.color_node import ColorGradeNode, VibranceNode
from image_editor_ai.nodes.denoise_node import DenoiseNode
from image_editor_ai.nodes.deblur_node import DeblurNode
from image_editor_ai.nodes.exposure_node import ExposureAdjustNode
from image_editor_ai.nodes.super_resolution_node import SuperResolutionNode
from image_editor_ai.nodes.diffusion import (
    BackgroundGenerationNode,
    ControlNetEditNode,
    DiffusionStyleNode,
    ObjectReplaceNode,
    SDXLInpaintNode,
    TextureChangeNode,
)
from image_editor_ai.orchestrator.agent_mode import AgentModeConfig, LangChainAgentExecutor
from image_editor_ai.orchestrator.langgraph_pipeline import LangGraphImageEditorPipeline, LangGraphPipelineConfig
from image_editor_ai.planner.planner import LocalLlamaPlannerAgent
from image_editor_ai.utils.image_utils import load_image, save_image
from image_editor_ai.utils.logger import configure_logging


def build_registry() -> NodeRegistry:
    registry = NodeRegistry()
    registry.register("denoise", DenoiseNode, category="classical_filters")
    registry.register("deblur", DeblurNode, category="classical_filters")
    registry.register("super_resolution", SuperResolutionNode, category="classical_filters")
    registry.register("exposure_adjust", ExposureAdjustNode, category="classical_filters")
    registry.register("face_brightness", FaceBrightnessNode, category="object_edit_nodes")
    registry.register("skin_smoothing", SkinSmoothingNode, category="object_edit_nodes")
    registry.register("vibrance", VibranceNode, category="style_transfer_nodes")
    registry.register("background_blur", BackgroundBlurNode, category="object_edit_nodes")
    registry.register("color_grade", ColorGradeNode, category="style_transfer_nodes")
    registry.register("diffusion_style_node", DiffusionStyleNode, category="diffusion_edit_nodes")
    registry.register("object_replace_node", ObjectReplaceNode, category="diffusion_edit_nodes")
    registry.register("texture_change_node", TextureChangeNode, category="diffusion_edit_nodes")
    registry.register("background_generation_node", BackgroundGenerationNode, category="diffusion_edit_nodes")
    registry.register("sdxl_inpaint_node", SDXLInpaintNode, category="diffusion_edit_nodes")
    registry.register("controlnet_edit_node", ControlNetEditNode, category="diffusion_edit_nodes")
    return registry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Modular AI Image Editor")
    parser.add_argument("--image_path", required=True, help="Input image path")
    parser.add_argument("--prompt", required=True, help="Edit instruction prompt")
    parser.add_argument("--output_dir", default="outputs", help="Output folder")
    parser.add_argument("--orchestrator", choices=["classic", "langgraph"], default="classic")
    parser.add_argument("--agent_mode", action="store_true", help="Use LangChain dynamic tool executor")
    parser.add_argument("--debug", action="store_true", help="Enable debug tracing and artifact export")
    parser.add_argument("--artifact_dir", default="outputs/debug", help="Debug artifact directory")
    parser.add_argument("--log_level", default="INFO", help="Logging level")
    parser.add_argument("--log_file", default=None, help="Optional log file path")
    parser.add_argument("--show_intermediate", action="store_true", help="Save intermediate stage images")
    parser.add_argument(
        "--llama_model",
        default="Llama-3.2-1B-Instruct",
        help="Planner model label or local GGUF path when --use_llama_cpp is enabled",
    )
    parser.add_argument(
        "--use_llama_cpp",
        action="store_true",
        help="Enable local llama.cpp planner backend (requires llama-cpp-python and a GGUF model path)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logging(log_level=args.log_level, log_file=args.log_file)

    planner = LocalLlamaPlannerAgent(model_name=args.llama_model, use_llama_cpp=args.use_llama_cpp)
    enhancer = RealESRGANEnhancer(EnhancerConfig(model_name="realesrgan-stub", upscale_factor=1))
    discriminator = StyleDiscriminator(DiscriminatorConfig(threshold=0.55))
    registry = build_registry()

    if args.agent_mode:
        image = load_image(args.image_path)
        pipeline = LangGraphImageEditorPipeline.with_registry(
            registry=registry,
            planner=planner,
            enhancer=enhancer,
            discriminator=discriminator,
            max_workers=4,
            config=LangGraphPipelineConfig(max_retries=3, debug=args.debug, artifact_dir=args.artifact_dir),
        )
        executor = LangChainAgentExecutor(
            toolset=pipeline.toolset,
            config=AgentModeConfig(enabled=True, model_name=args.llama_model),
        )
        result = executor.run(image=image, prompt=args.prompt)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(args.output_dir, exist_ok=True)
        output_path = os.path.join(args.output_dir, f"edited_agent_{ts}.png")
        save_image(result["final_image"], output_path)

        report = result.get("quality_report", {})
        logger.info("agent mode output: %s", output_path)
        logger.info("agent tool sequence: %s", result.get("tool_sequence", []))
        print(f"Saved: {output_path}")
        print(
            "Status: "
            f"{'accepted' if report.get('accepted') else 'best-effort'}, "
            f"score={float(report.get('score', 0.0)):.3f}"
        )
        return

    if args.orchestrator == "langgraph":
        pipeline = LangGraphImageEditorPipeline.with_registry(
            registry=registry,
            planner=planner,
            enhancer=enhancer,
            discriminator=discriminator,
            max_workers=4,
            config=LangGraphPipelineConfig(max_retries=3, debug=args.debug, artifact_dir=args.artifact_dir),
        )
        state = pipeline.run(image_path=args.image_path, prompt=args.prompt, output_dir=args.output_dir)
        report = state.get("quality_report", {})
        logger.info("langgraph output: %s", state.get("output_path"))
        print(f"Saved: {state.get('output_path')}")
        print(
            "Status: "
            f"{'accepted' if state.get('accepted') else 'best-effort'}, "
            f"score={float(report.get('score', 0.0)):.3f}, "
            f"attempts={int(state.get('retry_count', 0)) + 1}"
        )
        return

    image = load_image(args.image_path)

    pipeline = ImageEditorPipeline.with_registry(
        registry=registry,
        planner=planner,
        enhancer=enhancer,
        discriminator=discriminator,
        max_workers=4,
    )

    result = pipeline.run(image=image, prompt=args.prompt, image_path=args.image_path)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"edited_{ts}.png")
    save_image(result.final_image, output_path)

    if args.show_intermediate and result.execution:
        for name, img in result.execution.intermediate.items():
            save_image(img, os.path.join(args.output_dir, f"{name}_{ts}.png"))

    status = "accepted" if result.accepted else "best-effort"
    print(f"Saved: {output_path}")
    print(f"Status: {status}, score={result.best_score:.3f}, attempts={result.attempts}")


if __name__ == "__main__":
    main()
