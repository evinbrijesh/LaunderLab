"""Empty-prompt Stable Diffusion img2img runner for s > 0."""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any

from PIL import Image

from launderlab.dataset.image_io import prepare_for_model, restore_from_model
from launderlab.errors import ConfigValidationError, ModelLoadError, OutOfMemoryError
from launderlab.hardware.detector import inspect_model_cache_for_profile
from launderlab.models.base import InferenceResult
from launderlab.models.registry import ModelProfile
from launderlab.models.vae_runner import _is_oom, resolve_snapshot_revision, resolve_torch_dtype


def _build_scheduler(scheduler_name: str, existing_config: Any) -> Any:
    from diffusers import (
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        EulerDiscreteScheduler,
        LMSDiscreteScheduler,
        PNDMScheduler,
    )

    registry = {
        "DDIMScheduler": DDIMScheduler,
        "EulerDiscreteScheduler": EulerDiscreteScheduler,
        "DPMSolverMultistepScheduler": DPMSolverMultistepScheduler,
        "PNDMScheduler": PNDMScheduler,
        "LMSDiscreteScheduler": LMSDiscreteScheduler,
    }
    if scheduler_name not in registry:
        raise ConfigValidationError(
            f"Unsupported scheduler '{scheduler_name}'. Choose from {sorted(registry)}."
        )
    return registry[scheduler_name].from_config(existing_config)


class Img2ImgRunner:
    """Runs empty-prompt Stable Diffusion img2img laundering for strength > 0."""

    def __init__(
        self,
        profile: ModelProfile,
        *,
        device: str = "cuda",
        dtype: str = "float16",
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
        enable_cpu_offload: bool = False,
        enable_vae_slicing: bool = True,
        enable_attention_slicing: bool = True,
        allow_pickle_weights: bool = False,
        pipeline: Any | None = None,
    ) -> None:
        if profile.mode != "img2img":
            raise ConfigValidationError(
                f"Img2ImgRunner requires an 'img2img' profile, got '{profile.mode}'."
            )
        self.profile = profile
        self.device = device
        self.requested_dtype = dtype
        self.revision = revision
        self.local_files_only = local_files_only
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.enable_cpu_offload = enable_cpu_offload
        self.enable_vae_slicing = enable_vae_slicing
        self.enable_attention_slicing = enable_attention_slicing
        self.allow_pickle_weights = allow_pickle_weights
        self._pipe = pipeline
        self._torch_dtype: Any = None
        self.resolved_dtype_name: str = dtype
        self.resolved_revision: str | None = revision

    def load(self) -> None:
        from diffusers import AutoPipelineForImage2Image

        self._torch_dtype, self.resolved_dtype_name = resolve_torch_dtype(
            self.requested_dtype, self.device
        )
        if self._pipe is not None:
            self.resolved_revision = self.revision or "injected"
            return

        load_kwargs: dict[str, Any] = {
            "torch_dtype": self._torch_dtype,
            "local_files_only": self.local_files_only,
            "use_safetensors": not self.allow_pickle_weights,
        }
        if self.cache_dir:
            load_kwargs["cache_dir"] = self.cache_dir
        if self.revision:
            load_kwargs["revision"] = self.revision

        try:
            # Disable NSFW black-box replacement for research dataset fidelity when supported.
            if "xl" not in self.profile.id.lower():
                load_kwargs["safety_checker"] = None
                load_kwargs["requires_safety_checker"] = False
                load_kwargs["feature_extractor"] = None
            try:
                pipe = AutoPipelineForImage2Image.from_pretrained(
                    self.profile.model_id, **load_kwargs
                )
            except TypeError:
                load_kwargs.pop("safety_checker", None)
                load_kwargs.pop("requires_safety_checker", None)
                load_kwargs.pop("feature_extractor", None)
                pipe = AutoPipelineForImage2Image.from_pretrained(
                    self.profile.model_id, **load_kwargs
                )
            except OSError:
                if not self.local_files_only:
                    raise
                cache_entry = inspect_model_cache_for_profile(
                    self.profile,
                    hub_cache_dir=Path(self.cache_dir).expanduser() if self.cache_dir else None,
                )
                if not (cache_entry.cached and cache_entry.snapshot_path):
                    raise
                local_kwargs = dict(load_kwargs)
                local_kwargs.pop("cache_dir", None)
                local_kwargs.pop("revision", None)
                pipe = AutoPipelineForImage2Image.from_pretrained(
                    str(cache_entry.snapshot_path), **local_kwargs
                )

            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if self.enable_vae_slicing and hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if self.enable_attention_slicing and hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()

            if (
                self.enable_cpu_offload
                and self.device == "cuda"
                and hasattr(pipe, "enable_model_cpu_offload")
            ):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(self.device)

            self._pipe = pipe
            cfg = getattr(pipe, "config", None)
            unet_cfg = getattr(getattr(pipe, "unet", None), "config", None)
            self.resolved_revision = resolve_snapshot_revision(
                self.profile,
                self.revision,
                self.cache_dir,
                cfg,
                unet_cfg,
            )
        except Exception as exc:
            if _is_oom(exc):
                raise OutOfMemoryError(
                    f"Insufficient memory loading img2img pipeline '{self.profile.model_id}' "
                    f"in {self.resolved_dtype_name}. Enable CPU offload or use a smaller profile."
                ) from exc
            raise ModelLoadError(
                f"Failed to load img2img pipeline '{self.profile.model_id}': {exc}"
            ) from exc

    def unload(self) -> None:
        import torch

        self._pipe = None
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run_image(
        self,
        image: Image.Image,
        *,
        seed: int | None = None,
        image_policy: str = "pad_to_multiple_of_8",
        strength: float = 0.10,
        num_inference_steps: int = 20,
        scheduler_name: str | None = None,
        latent_mode: str = "mean",
    ) -> InferenceResult:
        del latent_mode  # Controlled by img2img pipeline noise schedule.
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ConfigValidationError(
                f"Strength must be a finite numeric value, got {strength!r}."
            )
        strength_val = float(strength)
        if not math.isfinite(strength_val):
            raise ConfigValidationError(
                f"Strength must be a finite number between 0.01 and 1.00, got {strength!r}."
            )
        if abs(strength_val) < 1e-9:
            raise ConfigValidationError(
                "Strength 0.00 is handled by VAE encode-decode mode. "
                "Select that mode instead of img2img."
            )
        self.profile.supports_strengths.validate(strength_val, "img2img")

        effective_steps = int(num_inference_steps * strength_val)
        if effective_steps < 1:
            raise ConfigValidationError(
                f"With strength={strength_val:.2f} and inference_steps={num_inference_steps}, "
                "effective denoising steps would be 0. Increase inference_steps."
            )

        if self._pipe is None:
            self.load()
        assert self._pipe is not None

        import torch

        target_scheduler = scheduler_name or self.profile.default_scheduler
        if target_scheduler and getattr(self._pipe, "scheduler", None) is not None:
            current_name = self._pipe.scheduler.__class__.__name__
            if current_name != target_scheduler:
                self._pipe.scheduler = _build_scheduler(
                    target_scheduler, self._pipe.scheduler.config
                )

        active_scheduler = (
            self._pipe.scheduler.__class__.__name__
            if getattr(self._pipe, "scheduler", None) is not None
            else target_scheduler
        )

        orig_w, orig_h = image.size
        prepared, padding = prepare_for_model(
            image,
            policy=image_policy,
            multiple=self.profile.size_multiple,
            min_dimension=self.profile.min_dimension,
            max_dimension=self.profile.max_dimension,
        )

        resolved_seed = 12345 if seed is None else int(seed)
        gen_device = "cpu" if self.enable_cpu_offload else self.device
        generator = torch.Generator(device=gen_device).manual_seed(resolved_seed)

        start = time.perf_counter()
        result_out = None
        try:
            with torch.inference_mode():
                result_out = self._pipe(
                    prompt="",
                    negative_prompt="",
                    image=prepared,
                    strength=float(strength),
                    num_inference_steps=int(num_inference_steps),
                    generator=generator,
                    output_type="pil",
                )
        except Exception as exc:
            if _is_oom(exc):
                raise OutOfMemoryError(
                    f"CUDA out of memory during img2img inference on {prepared.size[0]}x{prepared.size[1]} "
                    f"with profile '{self.profile.id}'. Enable CPU offload, reduce resolution, "
                    "or switch to SD 1.5 VAE."
                ) from exc
            raise

        out_img = result_out.images[0]
        if out_img.mode != "RGB":
            out_img = out_img.convert("RGB")
        restored = restore_from_model(out_img, orig_w, orig_h, padding)
        duration_s = round(time.perf_counter() - start, 4)

        return InferenceResult(
            image=restored,
            duration_s=duration_s,
            model_id=self.profile.model_id,
            vae_id=self.profile.vae_id,
            checkpoint_revision=self.resolved_revision,
            mode="img2img",
            strength=float(strength),
            num_inference_steps=int(num_inference_steps),
            scheduler=active_scheduler,
            prompt="",
            negative_prompt="",
            seed=resolved_seed,
            latent_mode=None,
            dtype=self.resolved_dtype_name,
            device=self.device,
            input_width=orig_w,
            input_height=orig_h,
            processed_width=padding.processed_width,
            processed_height=padding.processed_height,
            padding_left=padding.padding_left,
            padding_right=padding.padding_right,
            padding_top=padding.padding_top,
            padding_bottom=padding.padding_bottom,
            scaling_factor=None,
        )
