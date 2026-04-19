from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


_DEFAULT_CONFIG: Dict[str, Any] = {
    "storage": {"root_dir": "~/.ai_editor/models"},
    "models": {
        "sam": {
            "repo_id": "facebook/sam-vit-base",
            "checkpoint_file": "sam_vit_b_01ec64.pth",
            "model_type": "vit_b",
            "version": "v3",
            "v3_model_name": "facebook/sam2-hiera-base-plus",
        },
        "clip": {"model_name": "openai/clip-vit-large-patch14"},
        "lpips": {"net": "alex"},
        "diffusion": {
            "model_name": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            "variant": "fp16",
            "use_safetensors": True,
        },
        "controlnet": {
            "enabled": False,
            "model_name": "diffusers/controlnet-canny-sdxl-1.0",
            "conditioning_scale": 0.7,
        },
    },
    "runtime": {
        "prefer_mps": True,
        "dev_mode": False,
        "sequential_execution_for_diffusion": True,
        "max_parallel_workers": 2,
    },
    "safety": {
        "input": {
            "min_resolution": 512,
            "max_resolution": 4096,
            "corruption_threshold": 0.01,
        },
        "quality": {
            "blur_threshold": 80.0,
            "noise_threshold": 18.0,
            "blockiness_threshold": 16.0,
            "dynamic_range_threshold": 40.0,
        },
        "segmentation": {
            "min_subject_area_ratio": 0.01,
            "min_confidence": 0.45,
            "prune_min_area_ratio": 0.005,
            "top_k_objects": 5,
            "small_mask_area_ratio": 0.003,
        },
        "edit_budget": {
            "max_exposure_adjustment": 0.22,
            "max_saturation_change": 0.25,
            "max_color_shift": 0.2,
        },
        "tile": {
            "tile_size": 1024,
            "overlap": 64,
        },
    },
}


@dataclass
class ModelPaths:
    root_dir: Path
    cache_dir: Path
    huggingface_dir: Path
    extras_dir: Path


class ModelLoader:
    """Loads runtime model config and resolves model cache locations."""

    def __init__(self, config_path: str = "models/config.yaml") -> None:
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.paths = self._resolve_paths()

    def _load_config(self) -> Dict[str, Any]:
        merged = {
            "storage": dict(_DEFAULT_CONFIG["storage"]),
            "models": {k: dict(v) for k, v in _DEFAULT_CONFIG["models"].items()},
            "runtime": dict(_DEFAULT_CONFIG["runtime"]),
            "safety": {k: dict(v) for k, v in _DEFAULT_CONFIG["safety"].items()},
        }

        if not self.config_path.exists():
            return merged

        try:
            import yaml  # type: ignore
        except Exception:
            # If PyYAML is unavailable, keep defaults.
            return merged

        try:
            user_cfg = yaml.safe_load(self.config_path.read_text()) or {}
        except Exception:
            return merged

        if isinstance(user_cfg, dict):
            for top_key in ("storage", "runtime"):
                if isinstance(user_cfg.get(top_key), dict):
                    merged[top_key].update(user_cfg[top_key])

            if isinstance(user_cfg.get("safety"), dict):
                for section, values in user_cfg["safety"].items():
                    if isinstance(values, dict):
                        merged["safety"].setdefault(section, {})
                        merged["safety"][section].update(values)

            if isinstance(user_cfg.get("models"), dict):
                for model_name, model_cfg in user_cfg["models"].items():
                    if isinstance(model_cfg, dict):
                        merged["models"].setdefault(model_name, {})
                        merged["models"][model_name].update(model_cfg)

        return merged

    def _resolve_paths(self) -> ModelPaths:
        root = Path(os.path.expanduser(str(self.config["storage"].get("root_dir", "~/.ai_editor/models"))))
        cache = root / "cache"
        huggingface_dir = root / "huggingface"
        extras_dir = root / "extras"
        root.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        huggingface_dir.mkdir(parents=True, exist_ok=True)
        extras_dir.mkdir(parents=True, exist_ok=True)
        return ModelPaths(root_dir=root, cache_dir=cache, huggingface_dir=huggingface_dir, extras_dir=extras_dir)

    def prefer_mps(self) -> bool:
        return bool(self.config.get("runtime", {}).get("prefer_mps", True))

    def dev_mode(self) -> bool:
        env = os.environ.get("AI_EDITOR_DEV_MODE")
        if env is not None:
            return env.strip().lower() in {"1", "true", "yes", "on"}
        return bool(self.config.get("runtime", {}).get("dev_mode", False))

    def diffusion_model_name(self) -> str:
        return str(self.config["models"]["diffusion"].get("model_name", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"))

    def clip_model_name(self) -> str:
        return str(self.config["models"]["clip"].get("model_name", "openai/clip-vit-large-patch14"))

    def lpips_net(self) -> str:
        return str(self.config["models"]["lpips"].get("net", "alex"))

    def sam_repo_id(self) -> str:
        return str(self.config["models"]["sam"].get("repo_id", "facebook/sam-vit-base"))

    def sam_checkpoint_file(self) -> str:
        return str(self.config["models"]["sam"].get("checkpoint_file", "sam_vit_b_01ec64.pth"))

    def sam_model_type(self) -> str:
        return str(self.config["models"]["sam"].get("model_type", "vit_b"))

    def sam_version(self) -> str:
        return str(self.config["models"]["sam"].get("version", "v1")).lower()

    def sam_v3_model_name(self) -> str:
        return str(self.config["models"]["sam"].get("v3_model_name", "facebook/sam2-hiera-base-plus"))

    def controlnet_enabled(self) -> bool:
        return bool(self.config["models"].get("controlnet", {}).get("enabled", False))

    def controlnet_model_name(self) -> str:
        return str(self.config["models"].get("controlnet", {}).get("model_name", "diffusers/controlnet-canny-sdxl-1.0"))

    def controlnet_conditioning_scale(self) -> float:
        return float(self.config["models"].get("controlnet", {}).get("conditioning_scale", 0.7))

    def safety_input(self) -> Dict[str, Any]:
        return dict(self.config.get("safety", {}).get("input", {}))

    def safety_quality(self) -> Dict[str, Any]:
        return dict(self.config.get("safety", {}).get("quality", {}))

    def safety_segmentation(self) -> Dict[str, Any]:
        return dict(self.config.get("safety", {}).get("segmentation", {}))

    def safety_edit_budget(self) -> Dict[str, Any]:
        return dict(self.config.get("safety", {}).get("edit_budget", {}))

    def safety_tile(self) -> Dict[str, Any]:
        return dict(self.config.get("safety", {}).get("tile", {}))

    def safety_small_mask_area_ratio(self) -> float:
        return float(self.config.get("safety", {}).get("segmentation", {}).get("small_mask_area_ratio", 0.003))

    def realesrgan_weights_path(self) -> Path:
        return self.paths.extras_dir / "RealESRGAN_x4plus.pth"

    def install_required_models(self) -> dict[str, str]:
        """Download required model artifacts into local cache."""

        from huggingface_hub import snapshot_download

        outputs: dict[str, str] = {}
        outputs["sam_v3"] = snapshot_download(
            repo_id=self.sam_v3_model_name(),
            cache_dir=str(self.paths.huggingface_dir),
        )
        outputs["sam_v1"] = snapshot_download(
            repo_id=self.sam_repo_id(),
            cache_dir=str(self.paths.huggingface_dir),
        )
        outputs["clip"] = snapshot_download(
            repo_id=self.clip_model_name(),
            cache_dir=str(self.paths.huggingface_dir),
        )
        outputs["sdxl"] = snapshot_download(
            repo_id=self.diffusion_model_name(),
            cache_dir=str(self.paths.huggingface_dir),
        )

        # LPIPS weights are downloaded by the package itself on first init.
        try:
            import lpips

            _ = lpips.LPIPS(net=self.lpips_net())
            outputs["lpips"] = "ok"
        except Exception as exc:
            outputs["lpips"] = f"deferred: {exc}"

        weights_path = self.realesrgan_weights_path()
        if not weights_path.exists():
            try:
                url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5/RealESRGAN_x4plus.pth"
                urllib.request.urlretrieve(url, str(weights_path))
                outputs["realesrgan"] = str(weights_path)
            except Exception as exc:
                outputs["realesrgan"] = f"deferred: {exc}"
        else:
            outputs["realesrgan"] = str(weights_path)
        return outputs

    def _hf_model_exists(self, model_id: str) -> bool:
        slug = f"models--{model_id.replace('/', '--')}"
        return (self.paths.huggingface_dir / slug).exists()

    def required_model_status(self) -> dict[str, bool]:
        return {
            "sam_v3": self._hf_model_exists(self.sam_v3_model_name()),
            "sam_v1": self._hf_model_exists(self.sam_repo_id()),
            "clip": self._hf_model_exists(self.clip_model_name()),
            "sdxl": self._hf_model_exists(self.diffusion_model_name()),
            "lpips": self._lpips_installed_or_cached(),
        }

    def optional_model_status(self) -> dict[str, bool]:
        return {
            "realesrgan": self.realesrgan_weights_path().exists(),
        }

    def _lpips_installed_or_cached(self) -> bool:
        try:
            import lpips

            _ = lpips.LPIPS(net=self.lpips_net())
            return True
        except Exception:
            return False
