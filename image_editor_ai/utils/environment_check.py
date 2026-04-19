from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class CheckItem:
    name: str
    ok: bool
    detail: str


def _check_import(module_name: str, import_name: str | None = None) -> CheckItem:
    try:
        importlib.import_module(import_name or module_name)
        return CheckItem(name=module_name, ok=True, detail="installed")
    except Exception as exc:
        return CheckItem(name=module_name, ok=False, detail=f"missing ({exc})")


def run_environment_check() -> Dict[str, object]:
    from image_editor_ai.models.model_loader import ModelLoader

    checks: List[CheckItem] = []
    checks.append(_check_import("torch"))
    checks.append(_check_import("diffusers"))
    checks.append(_check_import("transformers"))
    checks.append(_check_import("accelerate"))
    checks.append(_check_import("lpips"))
    checks.append(_check_import("segment_anything", "segment_anything"))
    checks.append(_check_import("opencv-python", "cv2"))
    checks.append(_check_import("safetensors"))
    checks.append(_check_import("timm"))
    checks.append(_check_import("huggingface-hub", "huggingface_hub"))
    checks.append(_check_import("Pillow", "PIL"))
    checks.append(_check_import("PyYAML", "yaml"))

    mps_available = False
    mps_built = False
    torch_ok = next((c for c in checks if c.name == "torch"), None)
    if torch_ok and torch_ok.ok:
        import torch  # type: ignore

        mps_built = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_built())
        mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

    loader = ModelLoader()
    model_root = str(loader.paths.root_dir)
    hf_cache = str(loader.paths.huggingface_dir)
    os.makedirs(model_root, exist_ok=True)
    os.makedirs(hf_cache, exist_ok=True)

    model_status = loader.required_model_status()
    optional_model_status = loader.optional_model_status()
    models_present = all(model_status.values())

    required_ok = all(c.ok for c in checks)
    ready_for_full = required_ok and mps_available and models_present

    return {
        "checks": checks,
        "required_ok": required_ok,
        "mps_built": mps_built,
        "mps_available": mps_available,
        "device": "mps" if mps_available else "cpu",
        "ready_for_full": ready_for_full,
        "model_root": model_root,
        "hf_cache": hf_cache,
        "controlnet_enabled": loader.controlnet_enabled(),
        "model_status": model_status,
        "optional_model_status": optional_model_status,
        "models_present": models_present,
    }


def format_environment_report(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("Environment Readiness Report")
    lines.append("----------------------------")
    for item in report["checks"]:
        status = "OK" if item.ok else "MISSING"
        lines.append(f"[{status}] {item.name}: {item.detail}")
    lines.append(f"MPS built: {report['mps_built']}")
    lines.append(f"MPS available: {report['mps_available']}")
    lines.append(f"Selected device: {report['device']}")
    lines.append(f"Model root: {report['model_root']}")
    lines.append(f"HF cache: {report['hf_cache']}")
    lines.append(f"ControlNet enabled in config: {report['controlnet_enabled']}")
    lines.append(f"Models present: {report['models_present']}")
    for name, ok in report.get("model_status", {}).items():
        lines.append(f" - required {name}: {'ok' if ok else 'missing'}")
    for name, ok in report.get("optional_model_status", {}).items():
        lines.append(f" - optional {name}: {'ok' if ok else 'missing'}")
    lines.append(f"Ready for full model run: {report['ready_for_full']}")
    return "\n".join(lines)
