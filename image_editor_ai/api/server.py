from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from image_editor_ai.api.run_editor import build_registry
from image_editor_ai.core.pipeline import ImageEditorPipeline
from image_editor_ai.discriminator.style_discriminator import DiscriminatorConfig, StyleDiscriminator
from image_editor_ai.enhancer.real_esrgan_enhancer import EnhancerConfig, RealESRGANEnhancer
from image_editor_ai.planner.planner import LocalLlamaPlannerAgent
from image_editor_ai.utils.environment_check import format_environment_report, run_environment_check
from image_editor_ai.utils.image_utils import load_image, save_image
from image_editor_ai.utils.logger import configure_logging


class EditRequest(BaseModel):
    image_path: str
    prompt: str
    output_dir: str = "outputs"
    use_llama_cpp: bool = False


app = FastAPI(title="Image Editor AI", version="1.0.0")


@app.on_event("startup")
def on_startup() -> None:
    configure_logging(log_level="INFO", log_file=None)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/env-check")
def env_check() -> dict:
    report = run_environment_check()
    return {
        "ready_for_full": report.get("ready_for_full", False),
        "device": report.get("device", "cpu"),
        "controlnet_enabled": report.get("controlnet_enabled", False),
        "text": format_environment_report(report),
    }


@app.post("/run")
def run_edit(req: EditRequest) -> dict:
    if not os.path.exists(req.image_path):
        raise HTTPException(status_code=404, detail=f"Image not found: {req.image_path}")

    image = load_image(req.image_path)
    planner = LocalLlamaPlannerAgent(use_llama_cpp=req.use_llama_cpp)
    enhancer = RealESRGANEnhancer(EnhancerConfig(model_name="realesrgan-stub", upscale_factor=1))
    discriminator = StyleDiscriminator(DiscriminatorConfig(threshold=0.55))
    pipeline = ImageEditorPipeline.with_registry(
        registry=build_registry(),
        planner=planner,
        enhancer=enhancer,
        discriminator=discriminator,
        max_workers=4,
    )

    result = pipeline.run(image=image, prompt=req.prompt, image_path=req.image_path)

    os.makedirs(req.output_dir, exist_ok=True)
    out_path = os.path.join(req.output_dir, f"edited_api_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    save_image(result.final_image, out_path)

    return {
        "output_path": out_path,
        "accepted": result.accepted,
        "best_score": result.best_score,
        "attempts": result.attempts,
    }
