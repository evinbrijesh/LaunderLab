"""Hardware-aware capability evaluation for model profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from launderlab.hardware.detector import SystemCapabilities
from launderlab.hardware.dry_run import DryRunResult
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry

CAPABILITY_STATUSES = (
    "available",
    "available_with_restrictions",
    "experimental",
    "blocked",
)

CORE_RUNTIME_MODULES = ("torch", "diffusers", "PIL", "numpy", "yaml")


@dataclass
class CapabilityResult:
    """Evaluated capability status and runtime recommendations for a profile."""

    profile_id: str
    label: str
    mode: str
    status: str
    reason: str
    restrictions: list[str] = field(default_factory=list)
    recommended_device: str = "cuda"
    recommended_dtype: str = "float16"
    recommended_batch_size: int = 1
    max_safe_batch_size: int = 1
    use_cpu_offload: bool = False
    use_vae_slicing: bool = True
    use_attention_slicing: bool = False
    cached_locally: bool = False
    dry_run: DryRunResult | None = None

    @property
    def is_blocked(self) -> bool:
        return self.status == "blocked"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_profile_capability(
    profile: ModelProfile,
    system: SystemCapabilities,
    *,
    dry_run: DryRunResult | None = None,
) -> CapabilityResult:
    """Determine whether a model profile is available, restricted, experimental, or blocked."""
    cached = bool(system.model_cache.get(profile.id) and system.model_cache[profile.id].cached)

    missing_pkgs = [
        pkg
        for pkg in CORE_RUNTIME_MODULES
        if not system.packages.get(pkg, {}).get("installed", False)
    ]
    if profile.mode == "img2img" and not system.packages.get("transformers", {}).get(
        "installed", False
    ):
        missing_pkgs.append("transformers")

    if missing_pkgs:
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="blocked",
            reason=f"Missing required Python package(s): {', '.join(missing_pkgs)}.",
            cached_locally=cached,
            dry_run=dry_run,
        )

    if dry_run is not None and not dry_run.skipped and not dry_run.passed:
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="blocked",
            reason=dry_run.reason,
            restrictions=["Blocked by failed dry-run"],
            recommended_device=dry_run.device,
            recommended_dtype=dry_run.dtype,
            recommended_batch_size=1,
            max_safe_batch_size=1,
            cached_locally=cached,
            dry_run=dry_run,
        )

    # CPU-only path
    if not system.cuda_available:
        if not profile.cpu_supported:
            return CapabilityResult(
                profile_id=profile.id,
                label=profile.label,
                mode=profile.mode,
                status="blocked",
                reason=(
                    "CUDA is unavailable. The selected profile requires a CUDA-capable GPU. "
                    "Choose a VAE-only CPU-compatible profile or enable a CUDA environment."
                ),
                recommended_device="cpu",
                recommended_dtype="float32",
                cached_locally=cached,
                dry_run=dry_run,
            )

        if system.ram_available_gb < 2.0:
            return CapabilityResult(
                profile_id=profile.id,
                label=profile.label,
                mode=profile.mode,
                status="blocked",
                reason=(
                    f"Only {system.ram_available_gb:.1f} GB RAM is available; at least 2.0 GB "
                    "is needed for CPU VAE execution."
                ),
                recommended_device="cpu",
                recommended_dtype="float32",
                cached_locally=cached,
                dry_run=dry_run,
            )

        cpu_restrictions = [
            "CPU fallback mode (CUDA unavailable)",
            "dtype forced to float32",
            "batch size fixed to 1",
            "recommended max dimension <= 768px for practical runtime",
        ]
        if profile.id == "sdxl_vae":
            cpu_restrictions.append("SDXL VAE on CPU is slow; prefer small batches")
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="available_with_restrictions",
            reason="CUDA unavailable; running in CPU-only VAE fallback mode.",
            restrictions=cpu_restrictions,
            recommended_device="cpu",
            recommended_dtype="float32",
            recommended_batch_size=1,
            max_safe_batch_size=1,
            use_cpu_offload=False,
            use_vae_slicing=profile.supports_vae_slicing,
            use_attention_slicing=False,
            cached_locally=cached,
            dry_run=dry_run,
        )

    # CUDA is available
    if not system.cuda_kernel_compatible:
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="blocked",
            reason=(
                f"Detected GPU {system.gpu_name or 'CUDA device'} ({system.gpu_compute_capability}) "
                f"is not supported by installed PyTorch CUDA kernels ({system.gpu_arch_list}). "
                "Install a PyTorch CUDA build compatible with your GPU architecture."
            ),
            recommended_device="cuda",
            recommended_dtype=profile.default_dtype,
            cached_locally=cached,
            dry_run=dry_run,
        )

    vram_total = system.vram_total_gb or 0.0
    vram_free = system.vram_free_gb if system.vram_free_gb is not None else vram_total

    # Check hard VRAM minimum (allowing CPU offload if supported by profile & within a modest margin)
    effective_min = profile.min_vram_gb
    if vram_total < effective_min:
        if profile.cpu_supported and vram_total < 2.0:
            return CapabilityResult(
                profile_id=profile.id,
                label=profile.label,
                mode=profile.mode,
                status="available_with_restrictions",
                reason=(
                    f"GPU total VRAM ({vram_total:.1f} GB) is below {effective_min:.1f} GB; "
                    "falling back to CPU float32 execution."
                ),
                restrictions=["CPU fallback due to low GPU VRAM", "batch size fixed to 1"],
                recommended_device="cpu",
                recommended_dtype="float32",
                recommended_batch_size=1,
                max_safe_batch_size=1,
                use_vae_slicing=True,
                cached_locally=cached,
                dry_run=dry_run,
            )
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="blocked",
            reason=(
                f"Detected GPU VRAM ({vram_total:.1f} GB total, {vram_free:.1f} GB free) "
                f"is below the minimum {effective_min:.1f} GB required for '{profile.label}'."
            ),
            recommended_device="cuda",
            recommended_dtype=profile.default_dtype,
            cached_locally=cached,
            dry_run=dry_run,
        )

    if vram_free < effective_min * 0.70 and not (dry_run and dry_run.passed):
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="blocked",
            reason=(
                f"Currently free GPU VRAM ({vram_free:.1f} GB) is too low for '{profile.label}' "
                f"(needs ~{effective_min:.1f} GB). Close other GPU workloads or select SD 1.5 VAE."
            ),
            recommended_device="cuda",
            recommended_dtype=profile.default_dtype,
            cached_locally=cached,
            dry_run=dry_run,
        )

    restrictions: list[str] = []
    use_offload = False
    use_vae_slicing = profile.supports_vae_slicing
    use_attention_slicing = profile.supports_attention_slicing
    max_batch = profile.max_safe_batch_size

    # Tight / borderline VRAM: between min and recommended
    is_tight_vram = vram_total < profile.recommended_vram_gb or vram_free < profile.recommended_vram_gb * 0.85
    if is_tight_vram:
        max_batch = 1
        restrictions.append("batch size fixed to 1")
        if profile.supports_cpu_offload:
            use_offload = True
            restrictions.append("CPU offload enabled")
        if use_vae_slicing:
            restrictions.append("VAE slicing enabled")
        if use_attention_slicing:
            restrictions.append("attention slicing enabled")
        if vram_total < 5.0:
            restrictions.append(f"recommended max dimension <= {min(profile.recommended_max_dimension, 768)}px")

    if profile.experimental or (profile.mode == "img2img" and profile.id == "sdxl_img2img" and is_tight_vram):
        reason = (
            f"Estimated peak memory is close to available VRAM ({vram_free:.1f} GB free / "
            f"{vram_total:.1f} GB total vs {profile.recommended_vram_gb:.1f} GB recommended)."
            if is_tight_vram
            else "Profile is marked experimental on current hardware."
        )
        if dry_run and dry_run.passed:
            reason += f" Dry-run passed (peak {dry_run.peak_vram_gb} GB)."
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="experimental",
            reason=reason,
            restrictions=restrictions or ["batch size fixed to 1"],
            recommended_device="cuda",
            recommended_dtype=profile.default_dtype,
            recommended_batch_size=1,
            max_safe_batch_size=max_batch,
            use_cpu_offload=use_offload,
            use_vae_slicing=use_vae_slicing,
            use_attention_slicing=use_attention_slicing,
            cached_locally=cached,
            dry_run=dry_run,
        )

    if is_tight_vram:
        reason = (
            f"VRAM ({vram_free:.1f} GB free / {vram_total:.1f} GB total) is below the "
            f"{profile.recommended_vram_gb:.1f} GB recommended threshold; safe restrictions applied."
        )
        if dry_run and dry_run.passed:
            reason += f" Dry-run passed (peak {dry_run.peak_vram_gb} GB)."
        return CapabilityResult(
            profile_id=profile.id,
            label=profile.label,
            mode=profile.mode,
            status="available_with_restrictions",
            reason=reason,
            restrictions=restrictions,
            recommended_device="cuda",
            recommended_dtype=profile.default_dtype,
            recommended_batch_size=1,
            max_safe_batch_size=1,
            use_cpu_offload=use_offload,
            use_vae_slicing=use_vae_slicing,
            use_attention_slicing=use_attention_slicing,
            cached_locally=cached,
            dry_run=dry_run,
        )

    reason = (
        f"Passed hardware checks on {system.gpu_name or 'CUDA GPU'} "
        f"({vram_free:.1f} GB free / {vram_total:.1f} GB total VRAM)."
    )
    if dry_run and dry_run.passed:
        reason += f" Dry-run passed (peak {dry_run.peak_vram_gb} GB)."

    return CapabilityResult(
        profile_id=profile.id,
        label=profile.label,
        mode=profile.mode,
        status="available",
        reason=reason,
        restrictions=[],
        recommended_device="cuda",
        recommended_dtype=profile.default_dtype,
        recommended_batch_size=profile.default_batch_size,
        max_safe_batch_size=max_batch,
        use_cpu_offload=False,
        use_vae_slicing=use_vae_slicing,
        use_attention_slicing=use_attention_slicing,
        cached_locally=cached,
        dry_run=dry_run,
    )


def evaluate_all_profiles(
    system: SystemCapabilities,
    registry: ModelRegistry | None = None,
    dry_runs: dict[str, DryRunResult] | None = None,
) -> dict[str, CapabilityResult]:
    """Evaluate capability status for all registered model profiles."""
    reg = registry or load_model_registry()
    results: dict[str, CapabilityResult] = {}
    for profile in reg.list_profiles():
        dry_run = dry_runs.get(profile.id) if dry_runs else None
        results[profile.id] = evaluate_profile_capability(profile, system, dry_run=dry_run)
    return results
