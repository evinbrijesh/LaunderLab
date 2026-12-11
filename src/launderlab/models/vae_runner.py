"""Exact s = 0 pure VAE encode-decode runner (no text encoder, U-Net, or scheduler)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from launderlab.dataset.image_io import prepare_for_model, restore_from_model
from launderlab.errors import ConfigValidationError, ModelLoadError, OutOfMemoryError
from launderlab.hardware.detector import inspect_model_cache_for_profile
from launderlab.models.base import InferenceResult
from launderlab.models.registry import ModelProfile

DTYPE_NAMES = ("float16", "bfloat16", "float32")


def resolve_snapshot_revision(
    profile: ModelProfile,
    explicit_revision: str | None,
    cache_dir: str | None,
    *configs: Any,
) -> str | None:
    """Resolve checkpoint revision from explicit config, Diffusers metadata, or HF cache snapshot."""
    if explicit_revision:
        return explicit_revision
    for cfg in configs:
        if cfg is None:
            continue
        commit = cfg.get("_commit_hash") if isinstance(cfg, dict) else getattr(cfg, "_commit_hash", None)
        if commit:
            return str(commit)
    entry = inspect_model_cache_for_profile(
        profile,
        hub_cache_dir=Path(cache_dir).expanduser() if cache_dir else None,
    )
    if entry.cached and entry.snapshot_path:
        return Path(entry.snapshot_path).name
    return None


def resolve_torch_dtype(dtype_name: str, device: str) -> Any:
    import torch

    if dtype_name == "auto":
        dtype_name = "float32" if device == "cpu" else "float16"
    if device == "cpu" and dtype_name == "float16":
        dtype_name = "float32"
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ConfigValidationError(f"Unsupported dtype '{dtype_name}'.")
    return mapping[dtype_name], dtype_name


def _is_oom(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or isinstance(exc, MemoryError)
    )


class VaeRunner:
    """Runs pure deterministic VAE encode -> latent -> decode laundering at s = 0."""

    def __init__(
        self,
        profile: ModelProfile,
        *,
        device: str = "cuda",
        dtype: str = "float16",
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
        enable_vae_slicing: bool = True,
        allow_pickle_weights: bool = False,
        vae: Any | None = None,
    ) -> None:
        if profile.mode != "vae_encode_decode":
            raise ConfigValidationError(
                f"VaeRunner requires a 'vae_encode_decode' profile, got '{profile.mode}'."
            )
        self.profile = profile
        self.device = device
        self.requested_dtype = dtype
        self.revision = revision
        self.local_files_only = local_files_only
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.enable_vae_slicing = enable_vae_slicing
        self.allow_pickle_weights = allow_pickle_weights
        self._vae = vae
        self._torch_dtype: Any = None
        self.resolved_dtype_name: str = dtype
        self.resolved_revision: str | None = revision
        self.scaling_factor: float = 0.18215
        self.shift_factor: float = 0.0

    def load(self) -> None:
        from diffusers import AutoencoderKL

        self._torch_dtype, self.resolved_dtype_name = resolve_torch_dtype(
            self.requested_dtype, self.device
        )
        if self._vae is not None:
            self.scaling_factor = float(getattr(self._vae.config, "scaling_factor", 1.0) or 1.0)
            self.shift_factor = float(getattr(self._vae.config, "shift_factor", 0.0) or 0.0)
            self.resolved_revision = (
                self.revision
                or getattr(self._vae.config, "_commit_hash", None)
                or "injected"
            )
            return

        load_kwargs: dict[str, Any] = {
            "torch_dtype": self._torch_dtype,
            "local_files_only": self.local_files_only,
            "use_safetensors": not self.allow_pickle_weights,
        }
        if self.cache_dir:
            load_kwargs["cache_dir"] = self.cache_dir
        if self.profile.vae_subfolder:
            load_kwargs["subfolder"] = self.profile.vae_subfolder
        if self.revision:
            load_kwargs["revision"] = self.revision

        try:
            try:
                vae = AutoencoderKL.from_pretrained(self.profile.vae_id, **load_kwargs)
            except OSError:
                if not self.local_files_only:
                    raise
                cache_entry = inspect_model_cache_for_profile(
                    self.profile,
                    hub_cache_dir=Path(self.cache_dir).expanduser() if self.cache_dir else None,
                )
                if not (cache_entry.cached and cache_entry.snapshot_path):
                    raise
                local_target = (
                    Path(cache_entry.snapshot_path) / self.profile.vae_subfolder
                    if self.profile.vae_subfolder
                    else Path(cache_entry.snapshot_path)
                )
                local_kwargs = dict(load_kwargs)
                local_kwargs.pop("cache_dir", None)
                local_kwargs.pop("subfolder", None)
                local_kwargs.pop("revision", None)
                vae = AutoencoderKL.from_pretrained(str(local_target), **local_kwargs)
            vae.eval()
            if self.enable_vae_slicing and hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
            vae.to(self.device)
            self._vae = vae
            self.scaling_factor = float(getattr(vae.config, "scaling_factor", 1.0) or 1.0)
            self.shift_factor = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
            self.resolved_revision = resolve_snapshot_revision(
                self.profile,
                self.revision,
                self.cache_dir,
                getattr(vae, "config", None),
            )
        except Exception as exc:
            if _is_oom(exc):
                raise OutOfMemoryError(
                    f"Insufficient memory loading VAE '{self.profile.vae_id}' in "
                    f"{self.resolved_dtype_name} on {self.device}."
                ) from exc
            raise ModelLoadError(
                f"Failed to load VAE '{self.profile.vae_id}'"
                f"{' (subfolder=' + self.profile.vae_subfolder + ')' if self.profile.vae_subfolder else ''}: {exc}"
            ) from exc

    def unload(self) -> None:
        import torch

        self._vae = None
        gc.collect()
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run_image(
        self,
        image: Image.Image,
        *,
        seed: int | None = None,
        image_policy: str = "pad_to_multiple_of_8",
        strength: float = 0.0,
        num_inference_steps: int = 20,
        scheduler_name: str | None = None,
        latent_mode: str = "mean",
    ) -> InferenceResult:
        del num_inference_steps, scheduler_name  # Explicitly unused for s = 0 VAE path.
        if abs(strength) > 1e-9:
            raise ConfigValidationError(
                f"VAE encode-decode mode requires exact strength 0.00, got {strength:.4f}."
            )
        if latent_mode not in {"mean", "sample"}:
            raise ConfigValidationError(f"Unsupported latent_mode '{latent_mode}'.")
        if self._vae is None:
            self.load()
        assert self._vae is not None

        import torch

        orig_w, orig_h = image.size
        prepared, padding = prepare_for_model(
            image,
            policy=image_policy,
            multiple=self.profile.size_multiple,
            min_dimension=self.profile.min_dimension,
            max_dimension=self.profile.max_dimension,
        )

        start = time.perf_counter()
        tensor_in = None
        latent_dist = None
        latents = None
        decoded = None
        try:
            arr = np.asarray(prepared, dtype=np.float32)
            # Normalize [0, 255] -> [-1.0, 1.0], layout NCHW
            arr = arr / 127.5 - 1.0
            tensor_in = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            tensor_in = tensor_in.to(device=self.device, dtype=self._torch_dtype)

            with torch.inference_mode():
                encoded = self._vae.encode(tensor_in)
                latent_dist = encoded.latent_dist
                if latent_mode == "mean":
                    latents = latent_dist.mean
                else:
                    gen_seed = 12345 if seed is None else int(seed)
                    generator = torch.Generator(device="cpu").manual_seed(gen_seed)
                    latents = latent_dist.sample(generator=generator)

                # Apply and invert the model's configured scaling/shift factors explicitly.
                scaled = (latents - self.shift_factor) * self.scaling_factor
                decode_input = (scaled / self.scaling_factor) + self.shift_factor

                decoded = self._vae.decode(decode_input).sample
                decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
                out_np = (
                    decoded.squeeze(0)
                    .permute(1, 2, 0)
                    .detach()
                    .float()
                    .cpu()
                    .numpy()
                )
        except Exception as exc:
            if _is_oom(exc):
                raise OutOfMemoryError(
                    f"Out of memory during VAE encode-decode on {prepared.size[0]}x{prepared.size[1]} "
                    f"with profile '{self.profile.id}'. Reduce resolution or use CPU fallback."
                ) from exc
            raise
        finally:
            del tensor_in, latent_dist, latents, decoded

        out_uint8 = (out_np * 255.0).round().clip(0, 255).astype(np.uint8)
        out_img = Image.fromarray(out_uint8, mode="RGB")
        restored = restore_from_model(out_img, orig_w, orig_h, padding)
        duration_s = round(time.perf_counter() - start, 4)

        return InferenceResult(
            image=restored,
            duration_s=duration_s,
            model_id=self.profile.model_id,
            vae_id=self.profile.vae_id,
            checkpoint_revision=self.resolved_revision,
            mode="vae_encode_decode",
            strength=0.0,
            num_inference_steps=None,
            scheduler=None,
            prompt=None,
            negative_prompt=None,
            seed=seed if latent_mode == "sample" else None,
            latent_mode=latent_mode,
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
            scaling_factor=self.scaling_factor,
        )
