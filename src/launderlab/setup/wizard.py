"""Hardware-aware bundle recommendation, CUDA verification, and model dry-run validator."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from launderlab.hardware.capability import CapabilityResult
from launderlab.hardware.detector import SystemCapabilities, inspect_model_cache_for_profile
from launderlab.hardware.dry_run import run_profile_dry_run
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.setup.model_cache import ModelReadinessRow, build_model_readiness_table
from launderlab.storage.model_cache import (
    ModelCacheRecord,
    compute_directory_size_bytes,
    load_model_cache_state,
    save_model_cache_state,
)


@dataclass(frozen=True)
class CudaCheckResult:
    """Result of executing a lightweight real CUDA tensor test."""

    cuda_available: bool
    passed: bool
    device_name: str | None
    duration_s: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BundleRecommendation:
    """Hardware-tailored recommended download bundle and per-profile guidance."""

    bundle_id: str
    bundle_label: str
    recommended_profiles: list[str] = field(default_factory=list)
    optional_profiles: list[str] = field(default_factory=list)
    not_recommended_profiles: list[str] = field(default_factory=list)
    blocked_profiles: list[str] = field(default_factory=list)
    recommendations_by_profile: dict[str, str] = field(default_factory=dict)
    total_recommended_download_gb: float = 0.0
    required_disk_gb: float = 0.0
    readiness_rows: list[ModelReadinessRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_cuda_smoke_check(system: SystemCapabilities) -> CudaCheckResult:
    """Test basic CUDA tensor execution to confirm GPU kernels run cleanly."""
    start = time.perf_counter()
    if not system.cuda_available:
        return CudaCheckResult(
            cuda_available=False,
            passed=False,
            device_name=None,
            duration_s=round(time.perf_counter() - start, 4),
            message="CUDA unavailable; CPU-only VAE fallback active.",
        )

    try:
        import torch

        with torch.inference_mode():
            a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
            b = torch.randn((64, 64), device="cuda", dtype=torch.float16)
            c = torch.matmul(a, b)
            _ = float(c[0, 0].item())
            del a, b, c
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return CudaCheckResult(
            cuda_available=True,
            passed=True,
            device_name=system.gpu_name,
            duration_s=round(time.perf_counter() - start, 4),
            message=f"CUDA inference check passed on {system.gpu_name}.",
        )
    except Exception as exc:
        return CudaCheckResult(
            cuda_available=True,
            passed=False,
            device_name=system.gpu_name,
            duration_s=round(time.perf_counter() - start, 4),
            message=f"CUDA device detected but kernel test failed: {exc}",
        )


def recommend_model_bundle(
    system: SystemCapabilities,
    capabilities: dict[str, CapabilityResult],
    cache_records: dict[str, ModelCacheRecord],
    *,
    registry: ModelRegistry | None = None,
) -> BundleRecommendation:
    """Choose the safest practical bundle for the detected GPU/CPU tier."""
    reg = registry or load_model_registry()
    vram = system.vram_total_gb or 0.0

    if not system.cuda_available or not system.cuda_kernel_compatible:
        bundle_id = "cpu_basic"
        bundle_label = "Basic CPU Bundle (VAE-only)"
        rec_order = ["sd15_vae"]
        opt_order = ["sd15_pipeline_vae", "sd21_vae", "sdxl_vae"]
        not_rec_order: list[str] = []
    elif vram < 4.5:
        bundle_id = "basic_4gb"
        bundle_label = "Basic Bundle (Low-VRAM <= 4 GB)"
        rec_order = ["sd15_vae", "sd15_pipeline_vae", "sd15_img2img"]
        opt_order = ["sd21_vae"]
        not_rec_order = ["sd21_img2img", "sdxl_vae"]
    elif vram < 7.0:
        bundle_id = "standard_6gb"
        bundle_label = "Standard Bundle (6 GB VRAM)"
        rec_order = ["sd15_vae", "sd15_pipeline_vae", "sd15_img2img", "sd21_vae"]
        opt_order = ["sd21_img2img", "sdxl_vae"]
        not_rec_order = []
    else:
        bundle_id = "research_8gb"
        bundle_label = "Research Bundle (>= 8 GB VRAM)"
        rec_order = ["sd15_vae", "sd15_pipeline_vae", "sd15_img2img", "sd21_vae", "sd21_img2img", "sdxl_vae"]
        opt_order = ["sdxl_img2img"]
        not_rec_order = []

    recommended: list[str] = []
    optional: list[str] = []
    not_recommended: list[str] = []
    blocked: list[str] = []
    rec_labels: dict[str, str] = {}

    for prof in reg.list_profiles():
        cap = capabilities[prof.id]
        if cap.is_blocked:
            blocked.append(prof.id)
            rec_labels[prof.id] = "Blocked"
        elif prof.id in rec_order:
            recommended.append(prof.id)
            rec_labels[prof.id] = "Recommended"
        elif prof.id in opt_order:
            optional.append(prof.id)
            rec_labels[prof.id] = "Held-out testing" if prof.id == "sdxl_vae" else "Optional"
        elif prof.id in not_rec_order:
            not_recommended.append(prof.id)
            rec_labels[prof.id] = "Not recommended"
        else:
            optional.append(prof.id)
            rec_labels[prof.id] = "Optional"

    repo_dl: dict[str, float] = {}
    for pid in recommended:
        if cache_records.get(pid) and cache_records[pid].cached:
            continue
        p = reg.get(pid)
        repo_key = p.vae_id if p.mode == "vae_encode_decode" else p.model_id
        repo_dl[repo_key] = max(repo_dl.get(repo_key, 0.0), p.approx_download_size_gb)
    total_dl_gb = round(sum(repo_dl.values()), 2)
    rows = build_model_readiness_table(
        reg.list_profiles(), capabilities, cache_records, rec_labels
    )

    return BundleRecommendation(
        bundle_id=bundle_id,
        bundle_label=bundle_label,
        recommended_profiles=recommended,
        optional_profiles=optional,
        not_recommended_profiles=not_recommended,
        blocked_profiles=blocked,
        recommendations_by_profile=rec_labels,
        total_recommended_download_gb=total_dl_gb,
        required_disk_gb=round(total_dl_gb * 1.25, 2),
        readiness_rows=rows,
    )


def validate_downloaded_profile(
    profile: ModelProfile,
    system: SystemCapabilities,
    capability: CapabilityResult,
    *,
    model_cache_dir: Path,
    state_path: Path,
    allow_pickle_weights: bool = False,
    runner_factory: Callable[[ModelProfile, str, str, bool], Any] | None = None,
) -> ModelCacheRecord:
    """Verify loadability and run a single-image dry-run for a cached model profile."""
    records = load_model_cache_state(state_path)
    cache_entry = inspect_model_cache_for_profile(
        profile,
        hub_cache_dir=model_cache_dir,
        allow_pickle_weights=allow_pickle_weights,
    )
    if runner_factory is None and not cache_entry.cached:
        rec = records.get(profile.id) or ModelCacheRecord(
            profile=profile.id,
            model_id=profile.model_id,
            vae_id=profile.vae_id,
            approx_download_size_gb=profile.approx_download_size_gb,
        )
        rec.downloaded = False
        rec.cached = False
        rec.loadable = False
        rec.runtime_validated = False
        rec.notes = "Not cached locally; cannot validate."
        records[profile.id] = rec
        save_model_cache_state(records, state_path)
        return rec

    snapshot_path = cache_entry.snapshot_path
    revision = Path(snapshot_path).name if snapshot_path else None
    disk_bytes = (
        compute_directory_size_bytes(Path(snapshot_path)) if snapshot_path else 0
    )

    # Explicit loadability test first, then dry-run inference.
    loadable = False
    load_error: str | None = None
    runner = None
    device = capability.recommended_device
    dtype = capability.recommended_dtype

    try:
        if runner_factory is not None:
            runner = runner_factory(profile, device, dtype, False)
        else:
            from launderlab.models.img2img_runner import Img2ImgRunner
            from launderlab.models.vae_runner import VaeRunner

            if profile.mode == "vae_encode_decode":
                runner = VaeRunner(
                    profile=profile,
                    device=device,
                    dtype=dtype,
                    local_files_only=True,
                    cache_dir=model_cache_dir,
                    enable_vae_slicing=capability.use_vae_slicing,
                    allow_pickle_weights=allow_pickle_weights,
                )
            else:
                runner = Img2ImgRunner(
                    profile=profile,
                    device=device,
                    dtype=dtype,
                    local_files_only=True,
                    cache_dir=model_cache_dir,
                    enable_cpu_offload=capability.use_cpu_offload,
                    enable_vae_slicing=capability.use_vae_slicing,
                    enable_attention_slicing=capability.use_attention_slicing,
                    allow_pickle_weights=allow_pickle_weights,
                )
        if hasattr(runner, "load"):
            runner.load()
        loadable = True
    except Exception as exc:
        load_error = str(exc)
    finally:
        if runner is not None and hasattr(runner, "unload"):
            runner.unload()
        runner = None
        gc.collect()

    if not loadable:
        rec = ModelCacheRecord(
            profile=profile.id,
            model_id=profile.model_id,
            vae_id=profile.vae_id,
            local_path=snapshot_path,
            revision=revision,
            downloaded=True,
            cached=True,
            loadable=False,
            runtime_validated=False,
            disk_usage_bytes=disk_bytes,
            approx_download_size_gb=profile.approx_download_size_gb,
            notes=f"Model failed local load verification: {load_error}",
        )
        records[profile.id] = rec
        save_model_cache_state(records, state_path)
        return rec

    # Refresh system cache entry so dry-run recognizes freshly downloaded weights.
    refreshed_cache = dict(system.model_cache)
    refreshed_cache[profile.id] = cache_entry
    from dataclasses import replace

    system_for_dry_run = replace(system, model_cache=refreshed_cache)

    dry_run = run_profile_dry_run(
        profile,
        system_for_dry_run,
        dtype=dtype,
        device=device,
        allow_download=False,
        allow_pickle_weights=allow_pickle_weights,
        cache_dir=model_cache_dir,
        runner_factory=runner_factory,
    )

    rec = ModelCacheRecord(
        profile=profile.id,
        model_id=profile.model_id,
        vae_id=profile.vae_id,
        local_path=snapshot_path,
        revision=revision,
        downloaded=True,
        cached=True,
        loadable=True,
        runtime_validated=dry_run.passed,
        last_validation_time=datetime.now(UTC).isoformat(),
        validated_on_gpu=system.gpu_name or "CPU-only",
        validated_pytorch_version=system.pytorch_version,
        validated_peak_vram_gb=dry_run.peak_vram_gb,
        disk_usage_bytes=disk_bytes,
        approx_download_size_gb=profile.approx_download_size_gb,
        notes=dry_run.reason,
    )
    records[profile.id] = rec
    save_model_cache_state(records, state_path)
    return rec
