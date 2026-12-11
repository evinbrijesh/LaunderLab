"""Safe memory/execution dry-run validation for model profiles."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from launderlab.hardware.detector import SystemCapabilities
from launderlab.models.registry import ModelProfile


@dataclass
class DryRunResult:
    """Outcome of running a synthetic single-tensor dry-run check."""

    profile_id: str
    passed: bool
    skipped: bool
    device: str
    dtype: str
    resolution: int
    peak_vram_gb: float | None
    duration_s: float
    reason: str
    oom_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_oom_exception(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or isinstance(exc, MemoryError)
    )


def run_profile_dry_run(
    profile: ModelProfile,
    system: SystemCapabilities,
    *,
    resolution: int = 512,
    dtype: str | None = None,
    device: str | None = None,
    allow_download: bool = False,
    allow_pickle_weights: bool = False,
    cache_dir: str | Path | None = None,
    runner_factory: Callable[[ModelProfile, str, str, bool], Any] | None = None,
) -> DryRunResult:
    """Execute one synthetic test inference to verify device/dtype memory safety."""
    start = time.perf_counter()
    target_device = device or ("cuda" if system.cuda_available else "cpu")
    if target_device == "cuda" and not system.cuda_available:
        return DryRunResult(
            profile_id=profile.id,
            passed=False,
            skipped=True,
            device="cuda",
            dtype=dtype or profile.default_dtype,
            resolution=resolution,
            peak_vram_gb=None,
            duration_s=round(time.perf_counter() - start, 4),
            reason="CUDA is unavailable on this host.",
        )

    target_dtype = dtype or ("float32" if target_device == "cpu" else profile.default_dtype)
    if target_device == "cpu" and target_dtype == "float16":
        target_dtype = "float32"

    cache_entry = system.model_cache.get(profile.id)
    if runner_factory is None and not allow_download and (cache_entry is None or not cache_entry.cached):
        return DryRunResult(
            profile_id=profile.id,
            passed=False,
            skipped=True,
            device=target_device,
            dtype=target_dtype,
            resolution=resolution,
            peak_vram_gb=None,
            duration_s=round(time.perf_counter() - start, 4),
            reason=(
                f"Model weights for '{profile.id}' are not cached locally. "
                "Dry-run skipped to avoid unexpected multi-GB download."
            ),
        )

    import torch

    if target_device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    runner = None
    peak_gb: float | None = None
    try:
        if runner_factory is not None:
            runner = runner_factory(profile, target_device, target_dtype, allow_download)
        else:
            from launderlab.models.img2img_runner import Img2ImgRunner
            from launderlab.models.vae_runner import VaeRunner

            use_offload = bool(
                profile.supports_cpu_offload
                and target_device == "cuda"
                and (system.vram_total_gb or 0.0) < profile.recommended_vram_gb
            )
            if profile.mode == "vae_encode_decode":
                runner = VaeRunner(
                    profile=profile,
                    device=target_device,
                    dtype=target_dtype,
                    local_files_only=not allow_download,
                    cache_dir=cache_dir,
                    enable_vae_slicing=profile.supports_vae_slicing,
                    allow_pickle_weights=allow_pickle_weights,
                )
            else:
                runner = Img2ImgRunner(
                    profile=profile,
                    device=target_device,
                    dtype=target_dtype,
                    local_files_only=not allow_download,
                    cache_dir=cache_dir,
                    enable_cpu_offload=use_offload,
                    enable_vae_slicing=profile.supports_vae_slicing,
                    enable_attention_slicing=profile.supports_attention_slicing,
                    allow_pickle_weights=allow_pickle_weights,
                )
            runner.load()

        synthetic_img = Image.new("RGB", (resolution, resolution), color=(127, 128, 129))
        if profile.mode == "vae_encode_decode":
            runner.run_image(synthetic_img, seed=12345, latent_mode="mean")
        else:
            runner.run_image(
                synthetic_img,
                strength=0.10,
                num_inference_steps=10,
                scheduler_name=profile.default_scheduler,
                seed=12345,
            )

        if target_device == "cuda":
            peak_bytes = torch.cuda.max_memory_allocated()
            peak_gb = round(peak_bytes / (1024**3), 4)

        return DryRunResult(
            profile_id=profile.id,
            passed=True,
            skipped=False,
            device=target_device,
            dtype=target_dtype,
            resolution=resolution,
            peak_vram_gb=peak_gb,
            duration_s=round(time.perf_counter() - start, 4),
            reason="Dry-run completed successfully.",
        )
    except Exception as exc:
        oom = _is_oom_exception(exc)
        if oom:
            reason = (
                "The selected profile is blocked because the dry-run exceeded the available VRAM. "
                "Reduce resolution, use batch size 1, or select SD 1.5 VAE."
            )
        else:
            reason = f"Dry-run failed for profile '{profile.id}': {exc}"
        return DryRunResult(
            profile_id=profile.id,
            passed=False,
            skipped=False,
            device=target_device,
            dtype=target_dtype,
            resolution=resolution,
            peak_vram_gb=peak_gb,
            duration_s=round(time.perf_counter() - start, 4),
            reason=reason,
            oom_detected=oom,
        )
    finally:
        if runner is not None and hasattr(runner, "unload"):
            runner.unload()
        runner = None
        gc.collect()
        if target_device == "cuda":
            torch.cuda.empty_cache()
