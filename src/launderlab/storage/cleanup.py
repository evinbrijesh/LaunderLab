"""Safe temp cleanup and explicit destructive reset controls."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from launderlab.errors import ConfigValidationError, ResourceLockedError
from launderlab.storage.locks import ResourceLock, inspect_lock
from launderlab.storage.paths import StoragePaths, ensure_storage_dirs


def cleanup_tmp_dir(paths: StoragePaths, *, retention_hours: int = 24) -> int:
    """Remove expired temporary items in tmp/ without touching jobs, outputs, or models."""
    if not paths.tmp_dir.is_dir():
        return 0
    cutoff = time.time() - max(0, retention_hours) * 3600
    removed_count = 0
    for item in paths.tmp_dir.iterdir():
        try:
            mtime = item.stat().st_mtime
        except OSError:
            continue
        if retention_hours <= 0 or mtime <= cutoff:
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
            removed_count += 1
    return removed_count


def _assert_no_active_locks(paths: StoragePaths) -> None:
    dl_lock = inspect_lock(paths.models_dir / ".download.lock")
    if dl_lock is not None and dl_lock.is_pid_alive():
        raise ResourceLockedError(
            f"Cannot reset while model download lock is active (PID {dl_lock.pid})."
        )
    if paths.jobs_dir.is_dir():
        for entry in paths.jobs_dir.iterdir():
            if not entry.is_dir():
                continue
            jlock = inspect_lock(entry / ".lock")
            if jlock is not None and jlock.is_pid_alive():
                raise ResourceLockedError(
                    f"Cannot reset while job '{entry.name}' is locked by PID {jlock.pid}."
                )


def reset_application_data(
    paths: StoragePaths,
    *,
    confirmation_text: str,
    delete_models: bool = True,
) -> dict[str, object]:
    """Explicit destructive reset requiring exact confirmation string 'DELETE'."""
    if confirmation_text.strip() != "DELETE":
        raise ConfigValidationError(
            "Reset aborted: type exact confirmation string 'DELETE' to delete application data."
        )
    _assert_no_active_locks(paths)

    deleted_paths: list[str] = []
    targets: list[Path] = [
        paths.jobs_dir,
        paths.outputs_dir,
        paths.cache_dir,
        paths.logs_dir,
        paths.tmp_dir,
    ]
    if delete_models:
        targets.append(paths.models_dir)
        # Also remove cached repos inside custom model_cache_dir if inside data_root or explicit
        if paths.model_cache_dir.is_dir():
            for child in paths.model_cache_dir.iterdir():
                if child.name.startswith("models--"):
                    shutil.rmtree(child, ignore_errors=True)
                    deleted_paths.append(str(child))

    for target in targets:
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            deleted_paths.append(str(target))

    for state_file in (paths.setup_json_path, paths.app_state_path):
        if state_file.is_file():
            state_file.unlink(missing_ok=True)
            deleted_paths.append(str(state_file))

    # Recreate clean empty directory skeleton.
    ensure_storage_dirs(paths)
    # Clean stale download lock if one existed outside active processes.
    ResourceLock.recover_stale_lock(paths.models_dir / ".download.lock", force=True)

    return {
        "reset_completed": True,
        "deleted_models": delete_models,
        "deleted_count": len(deleted_paths),
        "deleted_paths": deleted_paths,
    }
