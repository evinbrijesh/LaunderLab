"""End-to-end first-run setup workflow tying scan, bundle selection, download, validation, and state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from launderlab import __version__
from launderlab.errors import SetupError
from launderlab.hardware.capability import evaluate_all_profiles
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.setup.downloader import download_profile_weights
from launderlab.setup.licence import validate_license_acceptance
from launderlab.setup.setup_state import SetupState, save_setup_state
from launderlab.setup.wizard import (
    BundleRecommendation,
    CudaCheckResult,
    recommend_model_bundle,
    run_cuda_smoke_check,
    validate_downloaded_profile,
)
from launderlab.storage.model_cache import refresh_model_cache_records
from launderlab.storage.paths import StoragePaths, ensure_storage_dirs, resolve_storage_paths
from launderlab.storage.persistent_state import scan_startup_state


@dataclass
class SetupExecutionResult:
    """Structured output returned by execute_setup_wizard."""

    setup_state: SetupState
    cuda_check: CudaCheckResult
    bundle: BundleRecommendation
    downloaded_results: list[dict[str, Any]] = field(default_factory=list)
    validation_results: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_bundle_selection(
    bundle_choice: str,
    recommendation: BundleRecommendation,
    custom_profiles: list[str] | None,
    registry: ModelRegistry,
) -> list[str]:
    """Resolve user choice ('recommended', 'basic', 'standard', 'research', 'custom', 'skip') to IDs."""
    if bundle_choice == "skip":
        return []
    if bundle_choice == "recommended":
        return list(recommendation.recommended_profiles)
    if bundle_choice == "basic":
        return [pid for pid in ("sd15_vae", "sd15_img2img") if pid in registry]
    if bundle_choice == "standard":
        return [pid for pid in ("sd15_vae", "sd15_img2img", "sd21_vae") if pid in registry]
    if bundle_choice == "research":
        return [
            pid
            for pid in ("sd15_vae", "sd15_img2img", "sd21_vae", "sd21_img2img", "sdxl_vae")
            if pid in registry
        ]
    if bundle_choice == "custom":
        selected = list(custom_profiles or [])
        for pid in selected:
            registry.get(pid)
        return selected
    raise SetupError(f"Unsupported setup bundle selection '{bundle_choice}'.")


def execute_setup_wizard(
    *,
    bundle_choice: str = "recommended",
    custom_profiles: list[str] | None = None,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    accept_licenses: bool = False,
    run_downloads: bool = True,
    run_validation: bool = True,
    registry: ModelRegistry | None = None,
    progress_callback: Callable[[str, str], None] | None = None,
    snapshot_download_fn: Callable[..., str] | None = None,
    runner_factory: Callable[[ModelProfile, str, str, bool], Any] | None = None,
) -> SetupExecutionResult:
    """Execute the full first-run setup sequence and persist setup.json + settings.yaml."""
    reg = registry or load_model_registry()
    paths: StoragePaths = resolve_storage_paths(
        data_root=data_root, model_cache_dir=model_cache_dir
    )
    ensure_storage_dirs(paths)

    startup = scan_startup_state(paths, registry=reg)
    system = startup.system
    caps = evaluate_all_profiles(system, registry=reg)
    cuda_check = run_cuda_smoke_check(system)
    bundle = recommend_model_bundle(system, caps, startup.model_records, registry=reg)

    selected_ids = resolve_bundle_selection(bundle_choice, bundle, custom_profiles, reg)
    selected_profiles = [reg.get(pid) for pid in selected_ids]

    # Never auto-download blocked profiles unless custom override isn't blocked.
    for prof in selected_profiles:
        if caps[prof.id].is_blocked:
            raise SetupError(
                f"Cannot select blocked profile '{prof.id}' during setup: {caps[prof.id].reason}"
            )

    if selected_profiles and run_downloads:
        validate_license_acceptance(selected_profiles, accepted=accept_licenses)

    downloaded_ids: list[str] = []
    validated_ids: list[str] = []
    dl_results: list[dict[str, Any]] = []
    val_results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for prof in selected_profiles:
        if run_downloads:
            try:
                dl_res = download_profile_weights(
                    prof,
                    model_cache_dir=paths.model_cache_dir,
                    models_dir=paths.models_dir,
                    progress_callback=progress_callback,
                    snapshot_download_fn=snapshot_download_fn,
                )
                dl_results.append(dl_res.to_dict())
                downloaded_ids.append(prof.id)
            except Exception as exc:
                msg = getattr(exc, "user_message", str(exc))
                errors.append({"profile": prof.id, "stage": "download", "error": msg})
                continue

        if run_validation:
            rec = validate_downloaded_profile(
                prof,
                system,
                caps[prof.id],
                model_cache_dir=paths.model_cache_dir,
                state_path=paths.model_state_path,
                runner_factory=runner_factory,
            )
            val_results.append(rec.to_dict())
            if rec.runtime_validated:
                validated_ids.append(prof.id)
            elif not rec.loadable or rec.notes:
                errors.append({"profile": prof.id, "stage": "validate", "error": rec.notes})

    # Reconcile any already-cached models even if skipped.
    refreshed = refresh_model_cache_records(
        state_path=paths.model_state_path,
        model_cache_dir=paths.model_cache_dir,
        system=system,
        registry=reg,
    )
    for pid, rec in refreshed.items():
        if rec.cached and pid not in downloaded_ids:
            downloaded_ids.append(pid)
        if rec.runtime_validated and pid not in validated_ids:
            validated_ids.append(pid)

    now_iso = datetime.now(UTC).isoformat()
    setup_state = SetupState(
        setup_version=1,
        completed=len(errors) == 0,
        completed_at=now_iso if len(errors) == 0 else None,
        skipped_downloads=(bundle_choice == "skip" or not run_downloads),
        app_version=__version__,
        data_root=str(paths.data_root),
        model_cache_dir=str(paths.model_cache_dir),
        gpu=system.gpu_name,
        vram_gb=system.vram_total_gb,
        cuda_available=system.cuda_available,
        pytorch_version=system.pytorch_version,
        selected_profiles=selected_ids,
        downloaded_profiles=sorted(set(downloaded_ids)),
        validated_profiles=sorted(set(validated_ids)),
        accepted_licenses=[p.id for p in selected_profiles if p.requires_license_acceptance]
        if accept_licenses
        else [],
        last_hardware_scan=now_iso,
    )
    save_setup_state(setup_state, paths.setup_json_path)

    # Persist data_root, model_cache_dir, and workspace_dir in settings.yaml
    from launderlab.config import AppSettings, load_app_settings, save_app_settings

    cur_settings = load_app_settings()
    updated_settings = AppSettings(
        data_root=str(paths.data_root),
        model_cache_dir=str(paths.model_cache_dir),
        workspace_dir=str(paths.jobs_dir),
        max_archive_size_mb=cur_settings.max_archive_size_mb,
        max_extracted_size_mb=cur_settings.max_extracted_size_mb,
        max_image_pixels=cur_settings.max_image_pixels,
        temp_retention_hours=cur_settings.temp_retention_hours,
        allow_risky_overrides=cur_settings.allow_risky_overrides,
        default_host=cur_settings.default_host,
        default_port=cur_settings.default_port,
        export_diagnostic_diff=cur_settings.export_diagnostic_diff,
    )
    save_app_settings(updated_settings)

    return SetupExecutionResult(
        setup_state=setup_state,
        cuda_check=cuda_check,
        bundle=bundle,
        downloaded_results=dl_results,
        validation_results=val_results,
        errors=errors,
    )
