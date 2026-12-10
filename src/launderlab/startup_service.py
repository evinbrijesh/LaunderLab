"""Shared internal startup, model-readiness, and folder utilities for UI and CLI."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from launderlab.config import AppSettings, load_app_settings, load_job_config
from launderlab.hardware.capability import CapabilityResult, evaluate_all_profiles
from launderlab.hardware.detector import SystemCapabilities
from launderlab.jobs.checkpoint import load_progress
from launderlab.models.registry import ModelRegistry, load_model_registry
from launderlab.setup.first_run import SetupExecutionResult, execute_setup_wizard
from launderlab.setup.wizard import (
    BundleRecommendation,
    CudaCheckResult,
    recommend_model_bundle,
    run_cuda_smoke_check,
    validate_downloaded_profile,
)
from launderlab.storage.locks import inspect_lock
from launderlab.storage.model_cache import ModelCacheRecord, compute_directory_size_bytes
from launderlab.storage.paths import StoragePaths, resolve_storage_paths
from launderlab.storage.persistent_state import StartupScanResult, scan_startup_state


@dataclass
class StartupOverview:
    """Unified startup check snapshot consumed by both UI dashboard and CLI doctor."""

    paths: StoragePaths
    startup: StartupScanResult
    system: SystemCapabilities
    cuda_check: CudaCheckResult
    capabilities: dict[str, CapabilityResult]
    bundle: BundleRecommendation
    ready_model_count: int
    cached_model_count: int
    unfinished_job_count: int
    system_status_label: str


def run_startup_checks(
    *,
    settings: AppSettings | None = None,
    registry: ModelRegistry | None = None,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    workspace_override: str | Path | None = None,
) -> StartupOverview:
    """Perform hardware scan, CUDA test, model cache check, and unfinished-job scan."""
    reg = registry or load_model_registry()
    cfg = settings or load_app_settings()
    paths = resolve_storage_paths(
        data_root=data_root or cfg.data_root,
        model_cache_dir=model_cache_dir or cfg.model_cache_dir,
    )
    startup = scan_startup_state(paths, registry=reg)
    sys_info = startup.system
    if workspace_override is not None:
        from launderlab.hardware.detector import detect_system_capabilities

        sys_info = detect_system_capabilities(
            workspace_dir=workspace_override,
            registry=reg,
            hub_cache_dir=paths.model_cache_dir,
        )

    caps = evaluate_all_profiles(sys_info, registry=reg)
    cuda_chk = run_cuda_smoke_check(sys_info)
    bundle = recommend_model_bundle(sys_info, caps, startup.model_records, registry=reg)

    ready_count = sum(1 for r in startup.model_records.values() if r.runtime_validated)
    cached_count = sum(1 for r in startup.model_records.values() if r.cached)
    unfinished_count = len(startup.unfinished_jobs)

    if startup.needs_first_run_setup:
        status_label = "First-run setup"
    elif startup.hardware_changed:
        status_label = "Hardware changed — recheck recommended"
    elif startup.missing_selected_models:
        status_label = "Models missing"
    elif ready_count == 0 and cached_count == 0:
        status_label = "Limited mode (no models downloaded)"
    else:
        status_label = "Ready"

    return StartupOverview(
        paths=paths,
        startup=startup,
        system=sys_info,
        cuda_check=cuda_chk,
        capabilities=caps,
        bundle=bundle,
        ready_model_count=ready_count,
        cached_model_count=cached_count,
        unfinished_job_count=unfinished_count,
        system_status_label=status_label,
    )


def install_recommended_models(
    *,
    bundle_choice: str = "recommended",
    custom_profiles: list[str] | None = None,
    accept_licenses: bool = True,
    run_downloads: bool = True,
    run_validation: bool = True,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    registry: ModelRegistry | None = None,
    progress_callback: Callable[[str, str], None] | None = None,
) -> SetupExecutionResult:
    """Install and validate selected/recommended models using the shared setup service."""
    return execute_setup_wizard(
        bundle_choice=bundle_choice,
        custom_profiles=custom_profiles,
        data_root=data_root,
        model_cache_dir=model_cache_dir,
        accept_licenses=accept_licenses,
        run_downloads=run_downloads,
        run_validation=run_validation,
        registry=registry,
        progress_callback=progress_callback,
    )


def validate_all_cached_models(
    overview: StartupOverview,
    *,
    registry: ModelRegistry | None = None,
) -> dict[str, ModelCacheRecord]:
    """Validate every currently cached non-blocked model on current hardware."""
    reg = registry or load_model_registry()
    results: dict[str, ModelCacheRecord] = dict(overview.startup.model_records)
    for prof in reg.list_profiles():
        rec = results.get(prof.id)
        cap = overview.capabilities[prof.id]
        if rec and rec.cached and not cap.is_blocked:
            results[prof.id] = validate_downloaded_profile(
                prof,
                overview.system,
                cap,
                model_cache_dir=overview.paths.model_cache_dir,
                state_path=overview.paths.model_state_path,
            )
    return results


def list_jobs_rich(
    settings: AppSettings,
    *,
    registry: ModelRegistry | None = None,
) -> list[dict[str, Any]]:
    """Return enriched job summaries for card-based UI rendering."""
    reg = registry or load_model_registry()
    jobs_root = Path(settings.workspace_dir).expanduser().resolve()
    if not jobs_root.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for entry in sorted(jobs_root.iterdir(), reverse=True):
        prog_path = entry / "progress.json"
        if not (entry.is_dir() and prog_path.is_file()):
            continue
        try:
            prog = load_progress(prog_path)
            cfg_path = entry / "job_config.yaml"
            cfg = load_job_config(cfg_path, registry=reg) if cfg_path.is_file() else None
            prof_label = reg.get(cfg.profile).label if cfg and cfg.profile in reg else (cfg.profile if cfg else "Unknown")
            lock_info = inspect_lock(entry / ".lock")
            zip_path = Path(prog.final_zip_path) if prog.final_zip_path else (entry / "laundered_dataset.zip")
            zip_bytes = zip_path.stat().st_size if zip_path.is_file() else 0
            dir_bytes = compute_directory_size_bytes(entry / "outputs")
            items.append(
                {
                    "job_id": prog.job_id,
                    "job_dir": str(entry),
                    "state": prog.state,
                    "profile": cfg.profile if cfg else "unknown",
                    "profile_label": prof_label,
                    "mode": cfg.mode if cfg else "unknown",
                    "strength": cfg.strength if cfg else 0.0,
                    "completed": prog.completed_count,
                    "failed": prog.failed_count,
                    "skipped": prog.skipped_count,
                    "total": prog.total_images,
                    "throughput": prog.throughput_img_per_s,
                    "eta_seconds": prog.eta_seconds,
                    "created_at": prog.created_at,
                    "updated_at": prog.updated_at,
                    "final_zip_path": str(zip_path) if zip_path.is_file() else None,
                    "manifest_path": str(entry / "manifest.csv") if (entry / "manifest.csv").is_file() else None,
                    "log_path": str(entry / "logs" / "processing.log") if (entry / "logs" / "processing.log").is_file() else None,
                    "size_bytes": zip_bytes if zip_bytes > 0 else dir_bytes,
                    "locked": lock_info is not None,
                    "lock_alive": lock_info.is_pid_alive() if lock_info else False,
                    "error_message": prog.error_message,
                    "failed_samples": prog.failed_samples,
                }
            )
        except Exception:
            continue
    return items


def open_local_folder(path: str | Path) -> str:
    """Open a local directory in the OS file manager when a desktop session is available."""
    target = Path(path).expanduser().resolve()
    if not target.exists():
        return f"Folder does not exist yet: {target}"
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(
                ["xdg-open", str(target)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return f"Opened folder: {target}"
    except Exception as exc:
        return f"Path: {target} (could not open desktop file manager: {exc})"
