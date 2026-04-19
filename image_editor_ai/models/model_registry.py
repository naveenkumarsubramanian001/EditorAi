from __future__ import annotations

from threading import Lock
from typing import Any

try:
    import torch
except Exception:  # pragma: no cover - optional dependency fallback
    torch = None  # type: ignore

from image_editor_ai.models.model_loader import ModelLoader


class ModelRegistry:
    """Lazily loads and caches heavyweight models for local inference."""

    def __init__(self, loader: ModelLoader | None = None) -> None:
        self.loader = loader or ModelLoader()
        self._models: dict[str, Any] = {}
        self._lock = Lock()

    def device(self) -> str:
        if torch is not None and self.loader.prefer_mps() and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _raise_or_none(self, component: str, exc: Exception):
        if self.loader.dev_mode():
            return None
        raise RuntimeError(
            f"Critical model '{component}' is unavailable. "
            "Run: python3 main.py --install_models and verify with --env_check"
        ) from exc

    def torch_dtype(self):
        if torch is None:
            return None
        return torch.float16 if self.device() == "mps" else torch.float32

    def get_sam(self):
        version = self.loader.sam_version()
        if version in {"v3", "sam3", "sam_v3"}:
            try:
                return self._get_sam_v3()
            except Exception as exc:
                if self.loader.dev_mode():
                    return self._get_sam_v1()
                self._raise_or_none("sam_v3", exc)
        try:
            return self._get_sam_v1()
        except Exception as exc:
            return self._raise_or_none("sam_v1", exc)

    def _get_sam_v1(self):
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        from huggingface_hub import hf_hub_download

        with self._lock:
            if "sam_v1_generator" in self._models:
                return self._models["sam_v1_generator"]

            ckpt = hf_hub_download(
                repo_id=self.loader.sam_repo_id(),
                filename=self.loader.sam_checkpoint_file(),
                cache_dir=str(self.loader.paths.huggingface_dir),
            )
            model_type = self.loader.sam_model_type()
            sam_model = sam_model_registry[model_type](checkpoint=ckpt)
            sam_model.to(device=self.device())
            generator = SamAutomaticMaskGenerator(
                sam_model,
                points_per_side=32,
                pred_iou_thresh=0.8,
                stability_score_thresh=0.9,
            )
            self._models["sam_v1_generator"] = generator
            return generator

    def _get_sam_v3(self):
        from transformers import pipeline

        with self._lock:
            if "sam_v3_segmenter" in self._models:
                return self._models["sam_v3_segmenter"]

            model_name = self.loader.sam_v3_model_name()
            device = self.device()
            segmenter = pipeline(
                task="mask-generation",
                model=model_name,
                device=device,
            )
            self._models["sam_v3_segmenter"] = segmenter
            return segmenter

    def get_clip(self):
        try:
            from transformers import CLIPModel, CLIPProcessor
        except Exception as exc:
            return self._raise_or_none("clip", exc)

        with self._lock:
            if "clip" in self._models and "clip_processor" in self._models:
                return self._models["clip"], self._models["clip_processor"]

            model_name = self.loader.clip_model_name()
            processor = CLIPProcessor.from_pretrained(model_name, cache_dir=str(self.loader.paths.huggingface_dir))
            model = CLIPModel.from_pretrained(model_name, cache_dir=str(self.loader.paths.huggingface_dir))
            model = model.to(self.device())
            model.eval()
            self._models["clip"] = model
            self._models["clip_processor"] = processor
            return model, processor

    def get_lpips(self):
        try:
            import lpips
        except Exception as exc:
            return self._raise_or_none("lpips", exc)

        with self._lock:
            if "lpips" in self._models:
                return self._models["lpips"]

            model = lpips.LPIPS(net=self.loader.lpips_net())
            model = model.to(self.device())
            model.eval()
            self._models["lpips"] = model
            return model

    def get_diffusion_pipeline(self):
        try:
            from diffusers import StableDiffusionXLInpaintPipeline
        except Exception as exc:
            return self._raise_or_none("sdxl", exc)

        with self._lock:
            if "sdxl_inpaint" in self._models:
                return self._models["sdxl_inpaint"]

            model_name = self.loader.diffusion_model_name()
            kwargs = {
                "use_safetensors": True,
                "cache_dir": str(self.loader.paths.huggingface_dir),
            }
            torch_dtype = self.torch_dtype()
            if torch_dtype is not None:
                kwargs["torch_dtype"] = torch_dtype
                kwargs["variant"] = "fp16" if self.device() == "mps" else None
            pipe = StableDiffusionXLInpaintPipeline.from_pretrained(model_name, **kwargs)
            pipe = pipe.to(self.device())

            # MPS friendly settings for lower memory peaks.
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
            try:
                pipe.enable_vae_tiling()
            except Exception:
                pass
            try:
                pipe.enable_sequential_cpu_offload()
            except Exception:
                pass

            self._models["sdxl_inpaint"] = pipe
            return pipe

    def get_vlm(self):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:
            return self._raise_or_none("vlm", exc)

        with self._lock:
            if "vlm_model" in self._models and "vlm_tokenizer" in self._models:
                return self._models["vlm_model"], self._models["vlm_tokenizer"]

            model_id = "vikhyatk/moondream2"
            revision = "2024-08-26"
            
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id, trust_remote_code=True, revision=revision, 
                    cache_dir=str(self.loader.paths.huggingface_dir)
                ).to(self.device())
                model.eval()
                
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id, revision=revision,
                    cache_dir=str(self.loader.paths.huggingface_dir)
                )
                
                self._models["vlm_model"] = model
                self._models["vlm_tokenizer"] = tokenizer
                return model, tokenizer
            except Exception as e:
                return self._raise_or_none("vlm", e)

    def warmup_required_models(self) -> dict[str, str]:
        status: dict[str, str] = {}
        try:
            self.get_sam()
            status["sam"] = "ok"
        except Exception as exc:
            status["sam"] = f"error: {exc}"

        try:
            self.get_clip()
            status["clip"] = "ok"
        except Exception as exc:
            status["clip"] = f"error: {exc}"

        try:
            self.get_lpips()
            status["lpips"] = "ok"
        except Exception as exc:
            status["lpips"] = f"error: {exc}"

        try:
            self.get_diffusion_pipeline()
            status["sdxl"] = "ok"
        except Exception as exc:
            status["sdxl"] = f"error: {exc}"

        try:
            self.get_vlm()
            status["vlm"] = "ok"
        except Exception as exc:
            status["vlm"] = f"error: {exc}"

        self.clear_mps_cache()
        return status

    def get_controlnet_pipeline(self):
        from diffusers import ControlNetModel, StableDiffusionXLControlNetInpaintPipeline

        with self._lock:
            if "sdxl_controlnet_inpaint" in self._models:
                return self._models["sdxl_controlnet_inpaint"]

            base_model_name = self.loader.diffusion_model_name()
            controlnet_name = self.loader.controlnet_model_name()
            kwargs = {
                "use_safetensors": True,
                "cache_dir": str(self.loader.paths.huggingface_dir),
            }
            torch_dtype = self.torch_dtype()
            if torch_dtype is not None:
                kwargs["torch_dtype"] = torch_dtype
                kwargs["variant"] = "fp16" if self.device() == "mps" else None

            controlnet = ControlNetModel.from_pretrained(controlnet_name, **kwargs)
            pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
                base_model_name,
                controlnet=controlnet,
                **kwargs,
            )
            pipe = pipe.to(self.device())

            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
            try:
                pipe.enable_vae_tiling()
            except Exception:
                pass
            try:
                pipe.enable_sequential_cpu_offload()
            except Exception:
                pass

            self._models["sdxl_controlnet_inpaint"] = pipe
            return pipe

    def clear_mps_cache(self) -> None:
        if torch is not None and self.device() == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()


_global_registry: ModelRegistry | None = None


def get_model_registry() -> ModelRegistry:
    global _global_registry
    if _global_registry is None:
        _global_registry = ModelRegistry()
    return _global_registry
