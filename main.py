from __future__ import annotations

import argparse
import os
from datetime import datetime
import subprocess
import sys

from image_editor_ai.api.run_editor import build_registry
from image_editor_ai.core.pipeline import ImageEditorPipeline, PipelineConfig
from image_editor_ai.discriminator.style_discriminator import DiscriminatorConfig, StyleDiscriminator
from image_editor_ai.enhancer.real_esrgan_enhancer import EnhancerConfig, RealESRGANEnhancer
from image_editor_ai.models import get_model_registry
from image_editor_ai.models.model_loader import ModelLoader
from image_editor_ai.orchestrator.agent_mode import AgentModeConfig, LangChainAgentExecutor
from image_editor_ai.orchestrator.langgraph_pipeline import LangGraphImageEditorPipeline, LangGraphPipelineConfig
from image_editor_ai.planner.planner import LocalLlamaPlannerAgent
from image_editor_ai.utils.environment_check import format_environment_report, run_environment_check
from image_editor_ai.utils.image_utils import load_image, save_image
from image_editor_ai.utils.logger import configure_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Image Editor main entrypoint")
    parser.add_argument(
        "--image_path",
        default="istockphoto-1395144844-612x612.jpg",
        help="Input image path",
    )
    parser.add_argument(
        "--prompt",
        default="make it look like a vintage instagram photo, blur background, brighten subject face, add vibrance to t-shirt",
        help="Natural language edit prompt",
    )
    parser.add_argument("--output_dir", default="outputs", help="Output folder")
    parser.add_argument("--mode", choices=["classic", "langgraph", "agent"], default="classic")
    parser.add_argument("--env_check", action="store_true", help="Run environment readiness check and exit")
    parser.add_argument("--install_models", action="store_true", help="Download required local models and exit")
    parser.add_argument("--warmup_models", action="store_true", help="Load SAM/CLIP/LPIPS/SDXL and verify initialization")
    parser.add_argument("--serve", action="store_true", help="Run FastAPI server with Uvicorn")
    parser.add_argument("--host", default="0.0.0.0", help="Server host for --serve")
    parser.add_argument("--port", type=int, default=8000, help="Server port for --serve")
    parser.add_argument("--debug", action="store_true", help="Enable debug artifact tracing")
    parser.add_argument("--debug_segmentation", action="store_true", help="Export segmentation diagnostics artifacts")
    parser.add_argument("--artifact_dir", default="outputs/debug", help="Debug artifact directory")
    parser.add_argument("--show_intermediate", action="store_true", help="Save intermediate outputs in classic mode")
    parser.add_argument("--log_level", default="INFO", help="Logging level")
    parser.add_argument("--log_file", default=None, help="Optional log file path")
    parser.add_argument(
        "--llama_model",
        default="Llama-3.2-1B-Instruct",
        help="Planner model label or local GGUF path when --use_llama_cpp is enabled",
    )
    parser.add_argument(
        "--use_llama_cpp",
        action="store_true",
        help="Enable local llama.cpp planner backend",
    )
    parser.add_argument("--dev_mode", action="store_true", help="Allow graceful fallbacks for missing models")
    return parser.parse_args()


def run_classic(args: argparse.Namespace) -> str:
    image = load_image(args.image_path)
    planner = LocalLlamaPlannerAgent(model_name=args.llama_model, use_llama_cpp=args.use_llama_cpp)
    enhancer = RealESRGANEnhancer(EnhancerConfig(model_name="realesrgan-stub", upscale_factor=1))
    discriminator = StyleDiscriminator(DiscriminatorConfig(threshold=0.55))

    pipeline = ImageEditorPipeline.with_registry(
        registry=build_registry(),
        planner=planner,
        enhancer=enhancer,
        discriminator=discriminator,
        max_workers=4,
    )
    pipeline.config = PipelineConfig(max_retries=3, collect_intermediate=True, artifact_dir=args.artifact_dir, debug_segmentation=args.debug_segmentation)

    result = pipeline.run(image=image, prompt=args.prompt, image_path=args.image_path)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, f"edited_{ts}.png")
    save_image(result.final_image, output_path)

    if args.show_intermediate and result.execution:
        for name, img in result.execution.intermediate.items():
            save_image(img, os.path.join(args.output_dir, f"{name}_{ts}.png"))

    status = "accepted" if result.accepted else "best-effort"
    print(f"Status: {status}, score={result.best_score:.3f}, attempts={result.attempts}")
    return output_path


def run_langgraph(args: argparse.Namespace) -> str:
    planner = LocalLlamaPlannerAgent(model_name=args.llama_model, use_llama_cpp=args.use_llama_cpp)
    enhancer = RealESRGANEnhancer(EnhancerConfig(model_name="realesrgan-stub", upscale_factor=1))
    discriminator = StyleDiscriminator(DiscriminatorConfig(threshold=0.55))

    pipeline = LangGraphImageEditorPipeline.with_registry(
        registry=build_registry(),
        planner=planner,
        enhancer=enhancer,
        discriminator=discriminator,
        max_workers=4,
        config=LangGraphPipelineConfig(max_retries=3, debug=args.debug, artifact_dir=args.artifact_dir),
    )

    state = pipeline.run(image_path=args.image_path, prompt=args.prompt, output_dir=args.output_dir)
    report = state.get("quality_report", {})
    print(
        "Status: "
        f"{'accepted' if state.get('accepted') else 'best-effort'}, "
        f"score={float(report.get('score', 0.0)):.3f}, "
        f"attempts={int(state.get('retry_count', 0)) + 1}"
    )
    return str(state.get("output_path"))


def run_agent(args: argparse.Namespace) -> str:
    image = load_image(args.image_path)
    planner = LocalLlamaPlannerAgent(model_name=args.llama_model, use_llama_cpp=args.use_llama_cpp)
    enhancer = RealESRGANEnhancer(EnhancerConfig(model_name="realesrgan-stub", upscale_factor=1))
    discriminator = StyleDiscriminator(DiscriminatorConfig(threshold=0.55))

    pipeline = LangGraphImageEditorPipeline.with_registry(
        registry=build_registry(),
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
    print(
        "Status: "
        f"{'accepted' if report.get('accepted') else 'best-effort'}, "
        f"score={float(report.get('score', 0.0)):.3f}"
    )
    return output_path


def main() -> None:
    args = parse_args()
    configure_logging(log_level=args.log_level, log_file=args.log_file)

    if args.dev_mode:
        os.environ["AI_EDITOR_DEV_MODE"] = "1"

    if args.env_check:
        report = run_environment_check()
        print(format_environment_report(report))
        return

    if args.install_models:
        loader = ModelLoader()
        outputs = loader.install_required_models()
        print("Installed model artifacts:")
        for k, v in outputs.items():
            print(f"- {k}: {v}")
        return

    if args.warmup_models:
        registry = get_model_registry()
        status = registry.warmup_required_models()
        print("Warmup status:")
        for k, v in status.items():
            print(f"- {k}: {v}")
        return

    if args.serve:
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "image_editor_ai.api.server:app",
            "--host",
            str(args.host),
            "--port",
            str(args.port),
            "--reload",
            "--log-level",
            "info",
        ]
        subprocess.run(cmd, check=True)
        return

    if args.mode == "classic":
        output_path = run_classic(args)
    elif args.mode == "langgraph":
        output_path = run_langgraph(args)
    else:
        output_path = run_agent(args)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
