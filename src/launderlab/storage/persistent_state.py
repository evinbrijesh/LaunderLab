"""Persistent application state and startup inspection across restarts."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from launderlab import __version__
from launderlab.hardware.detector import SystemCapabilities, detect_system_capabilities
from launderlab.models.registry import ModelRegistry, load_model_registry

if TYPE_CHECKING:
    from launderlab.setup.setup_state import SetupState
from launderlab.storage.locks import inspect_lock
from launderlab.storage.model_cache import (
    ModelCacheRecord,
    compute_directory_size_bytes,
    refresh_model_cache_records,
)
from launderlab.storage.paths import StoragePaths, atomic_replace, ensure_storage_dirs


@dataclass
class AppPersistentState:
    """Machine-local application state persisted in app_state.json."""

    app_version: str = __version__
    last_launched_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    last_gpu: str | None = None
    last_vram_gb: float | None = None
    last_cuda_available: bool = False
    last_pytorch_version: str | None = None
    last_job_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppPersistentState:
        return cls(
            app_version=str(data.get("app_version", __version__)),
            last_launched_at=str(data.get("last_launched_at", "")),
            last_gpu=data.get("last_gpu"),
            last_vram_gb=float(data["last_vram_gb"])
            if data.get("last_vram_gb") is not None
            else None,
            last_cuda_available=bool(data.get("last_cuda_available", False)),
            last_pytorch_version=data.get("last_pytorch_version"),
            last_job_id=data.get("last_job_id"),
        )


@dataclass
class StartupScanResult:
    """Complete startup assessment determining wizard vs main workspace routing."""

    paths: StoragePaths
    system: SystemCapabilities
    setup_state: SetupState | None
    needs_first_run_setup: bool
    hardware_changed: bool
    hardware_change_reasons: list[str]
    missing_selected_models: list[str]
    model_records: dict[str, ModelCacheRecord]
    unfinished_jobs: list[dict[str, Any]]
    active_or_stale_locks: list[dict[str, Any]]
    storage_usage_bytes: dict[str, int]


def load_app_persistent_state(path: Path) -> AppPersistentState | None:
    if not path.is_file():
        return None
    try:
        return AppPersistentState.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None


def save_app_persistent_state(state: AppPersistentState, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(state.to_dict(), handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(tmp, path)
    return path


def scan_unfinished_jobs(jobs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan persistent jobs_dir for incomplete jobs and any existing lock files."""
    from launderlab.jobs.checkpoint import load_progress

    unfinished: list[dict[str, Any]] = []
    locks: list[dict[str, Any]] = []
    if not jobs_dir.is_dir():
        return unfinished, locks

    unfinished_states = {
        "created",
        "validated",
        "waiting_for_confirmation",
        "running",
        "paused",
        "cancelled",
        "completed_with_errors",
        "failed",
    }

    for entry in sorted(jobs_dir.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        lock_file = entry / ".lock"
        lock_info = inspect_lock(lock_file)
        if lock_info is not None:
            locks.append(
                {
                    "job_id": entry.name,
                    "lock_path": str(lock_file),
                    "pid": lock_info.pid,
                    "alive": lock_info.is_pid_alive(),
                    "created_at": lock_info.created_at,
                }
            )
        prog_path = entry / "progress.json"
        if not prog_path.is_file():
            continue
        try:
            prog = load_progress(prog_path)
        except Exception:
            continue
        if prog.state in unfinished_states:
            unfinished.append(
                {
                    "job_id": prog.job_id,
                    "job_dir": str(entry),
                    "state": prog.state,
                    "completed": prog.completed_count,
                    "failed": prog.failed_count,
                    "total": prog.total_images,
                    "updated_at": prog.updated_at,
                    "locked": lock_info is not None,
                    "lock_alive": lock_info.is_pid_alive() if lock_info else False,
                }
            )
    return unfinished, locks


def scan_startup_state(
    paths: StoragePaths,
    *,
    registry: ModelRegistry | None = None,
    system: SystemCapabilities | None = None,
) -> StartupScanResult:
    """Run startup hardware check, cache reconciliation, and unfinished-job scan."""
    from launderlab.setup.setup_state import hardware_signature_changed, load_setup_state

    ensure_storage_dirs(paths)
    reg = registry or load_model_registry()
    sys_info = system or detect_system_capabilities(
        workspace_dir=paths.jobs_dir,
        registry=reg,
        hub_cache_dir=paths.model_cache_dir,
    )
    setup_state = load_setup_state(paths.setup_json_path)
    model_records = refresh_model_cache_records(
        state_path=paths.model_state_path,
        model_cache_dir=paths.model_cache_dir,
        system=sys_info,
        registry=reg,
    )

    needs_setup = setup_state is None or not setup_state.completed
    hw_changed = False
    hw_reasons: list[str] = []
    missing_models: list[str] = []

    if setup_state is not None and setup_state.completed:
        hw_changed, hw_reasons = hardware_signature_changed(setup_state, sys_info)
        for pid in setup_state.selected_profiles:
            rec = model_records.get(pid)
            if rec is None or not rec.cached:
                missing_models.append(pid)

    unfinished_jobs, locks = scan_unfinished_jobs(paths.jobs_dir)

    save_app_persistent_state(
        AppPersistentState(
            app_version=__version__,
            last_gpu=sys_info.gpu_name,
            last_vram_gb=sys_info.vram_total_gb,
            last_cuda_available=sys_info.cuda_available,
            last_pytorch_version=sys_info.pytorch_version,
        ),
        paths.app_state_path,
    )

    usage = {
        "jobs_bytes": compute_directory_size_bytes(paths.jobs_dir),
        "outputs_bytes": compute_directory_size_bytes(paths.outputs_dir),
        "tmp_bytes": compute_directory_size_bytes(paths.tmp_dir),
        "models_cache_bytes": sum(r.disk_usage_bytes for r in model_records.values()),
    }

    return StartupScanResult(
        paths=paths,
        system=sys_info,
        setup_state=setup_state,
        needs_first_run_setup=needs_setup,
        hardware_changed=hw_changed,
        hardware_change_reasons=hw_reasons,
        missing_selected_models=missing_models,
        model_records=model_records,
        unfinished_jobs=unfinished_jobs,
        active_or_stale_locks=locks,
        storage_usage_bytes=usage,
    )
