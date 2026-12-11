"""Persistent model cache inspection, four-stage readiness tracking, and disk cleanup."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from launderlab.hardware.detector import SystemCapabilities, inspect_model_cache_for_profile
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.storage.locks import ResourceLock
from launderlab.storage.paths import atomic_replace


@dataclass
class ModelCacheRecord:
    """Persistent per-profile model cache and runtime-validation state."""

    profile: str
    model_id: str
    vae_id: str
    local_path: str | None = None
    revision: str | None = None
    downloaded: bool = False
    cached: bool = False
    loadable: bool = False
    runtime_validated: bool = False
    last_validation_time: str | None = None
    validated_on_gpu: str | None = None
    validated_pytorch_version: str | None = None
    validated_peak_vram_gb: float | None = None
    disk_usage_bytes: int = 0
    approx_download_size_gb: float = 0.5
    notes: str = ""

    @property
    def status_label(self) -> str:
        if self.runtime_validated:
            return "Runtime-validated"
        if self.loadable:
            return "Loadable"
        if self.cached:
            return "Cached"
        if self.downloaded:
            return "Downloaded"
        return "Not downloaded"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCacheRecord:
        return cls(
            profile=str(data["profile"]),
            model_id=str(data["model_id"]),
            vae_id=str(data.get("vae_id") or data["model_id"]),
            local_path=data.get("local_path"),
            revision=data.get("revision"),
            downloaded=bool(data.get("downloaded", False)),
            cached=bool(data.get("cached", False)),
            loadable=bool(data.get("loadable", False)),
            runtime_validated=bool(data.get("runtime_validated", False)),
            last_validation_time=data.get("last_validation_time"),
            validated_on_gpu=data.get("validated_on_gpu"),
            validated_pytorch_version=data.get("validated_pytorch_version"),
            validated_peak_vram_gb=float(data["validated_peak_vram_gb"])
            if data.get("validated_peak_vram_gb") is not None
            else None,
            disk_usage_bytes=int(data.get("disk_usage_bytes", 0)),
            approx_download_size_gb=float(data.get("approx_download_size_gb", 0.5)),
            notes=str(data.get("notes", "")),
        )


def compute_directory_size_bytes(directory: Path) -> int:
    """Calculate actual disk footprint of a cached model repository, dereferencing symlinks once."""
    if not directory.is_dir():
        return 0
    seen_inodes: set[tuple[int, int]] = set()
    total = 0
    for root, _dirs, files in os.walk(directory, followlinks=True):
        for fname in files:
            fpath = Path(root) / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            inode_key = (st.st_dev, st.st_ino)
            if inode_key in seen_inodes:
                continue
            seen_inodes.add(inode_key)
            total += st.st_size
    return total


def load_model_cache_state(state_path: Path) -> dict[str, ModelCacheRecord]:
    """Load persisted model cache records from model_cache_state.json."""
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        items = raw.get("models", {}) if isinstance(raw, dict) else {}
        return {
            str(k): ModelCacheRecord.from_dict(v)
            for k, v in items.items()
            if isinstance(v, dict)
        }
    except Exception:
        return {}


def save_model_cache_state(records: dict[str, ModelCacheRecord], state_path: Path) -> Path:
    """Atomically persist model cache records."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    payload = {
        "updated_at": datetime.now(UTC).isoformat(),
        "models": {k: v.to_dict() for k, v in records.items()},
    }
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(tmp, state_path)
    return state_path


def _extract_revision_from_snapshot(snapshot_path: str | None) -> str | None:
    if not snapshot_path:
        return None
    return Path(snapshot_path).name


def refresh_model_cache_records(
    *,
    state_path: Path,
    model_cache_dir: Path,
    system: SystemCapabilities,
    registry: ModelRegistry | None = None,
    allow_pickle_weights: bool = False,
    persist: bool = True,
) -> dict[str, ModelCacheRecord]:
    """Reconcile persisted validation metadata with live Hugging Face cache presence."""
    reg = registry or load_model_registry()
    persisted = load_model_cache_state(state_path)
    current_gpu = system.gpu_name or "CPU-only"
    current_torch = system.pytorch_version

    updated: dict[str, ModelCacheRecord] = {}
    for prof in reg.list_profiles():
        cache_entry = inspect_model_cache_for_profile(
            prof,
            hub_cache_dir=model_cache_dir,
            allow_pickle_weights=allow_pickle_weights,
        )
        prev = persisted.get(prof.id)

        repo_dir = Path(cache_entry.cache_dir) if cache_entry.cache_dir else None
        disk_bytes = (
            compute_directory_size_bytes(Path(cache_entry.snapshot_path))
            if cache_entry.snapshot_path
            else (compute_directory_size_bytes(repo_dir) if repo_dir and repo_dir.is_dir() else 0)
        )
        revision = _extract_revision_from_snapshot(cache_entry.snapshot_path)

        # Invalidate loadable/runtime_validated if cache disappeared or GPU/PyTorch changed.
        env_matches = bool(
            prev is not None
            and prev.validated_on_gpu == current_gpu
            and prev.validated_pytorch_version == current_torch
            and prev.model_id == prof.model_id
        )
        loadable = bool(cache_entry.cached and prev is not None and prev.loadable)
        runtime_validated = bool(
            cache_entry.cached and prev is not None and prev.runtime_validated and env_matches
        )

        updated[prof.id] = ModelCacheRecord(
            profile=prof.id,
            model_id=prof.model_id,
            vae_id=prof.vae_id,
            local_path=cache_entry.snapshot_path or cache_entry.cache_dir,
            revision=revision or (prev.revision if prev else None),
            downloaded=cache_entry.cached,
            cached=cache_entry.cached,
            loadable=loadable,
            runtime_validated=runtime_validated,
            last_validation_time=prev.last_validation_time if runtime_validated and prev else None,
            validated_on_gpu=prev.validated_on_gpu if runtime_validated and prev else None,
            validated_pytorch_version=(
                prev.validated_pytorch_version if runtime_validated and prev else None
            ),
            validated_peak_vram_gb=(
                prev.validated_peak_vram_gb if runtime_validated and prev else None
            ),
            disk_usage_bytes=disk_bytes,
            approx_download_size_gb=prof.approx_download_size_gb,
            notes=cache_entry.notes,
        )

    if persist:
        save_model_cache_state(updated, state_path)
    return updated


def delete_cached_model(
    profile: ModelProfile,
    *,
    model_cache_dir: Path,
    state_path: Path,
    models_dir: Path,
) -> tuple[bool, str]:
    """Safely remove a cached model directory after checking the download lock."""
    lock_path = models_dir / ".download.lock"
    with ResourceLock(lock_path, resource="model_cache_cleanup"):
        cache_entry = inspect_model_cache_for_profile(profile, hub_cache_dir=model_cache_dir)
        repo_dir = Path(cache_entry.cache_dir) if cache_entry.cache_dir else None
        if (
            repo_dir
            and repo_dir.is_dir()
            and profile.mode == "vae_encode_decode"
            and profile.vae_subfolder
            and cache_entry.snapshot_path
            and (Path(cache_entry.snapshot_path) / "model_index.json").is_file()
        ):
            reg = load_model_registry()
            siblings = [
                p.id
                for p in reg.list_profiles()
                if p.id != profile.id
                and p.model_id == profile.vae_id
                and p.mode == "img2img"
            ]
            sibling_text = ", ".join(siblings) or "an img2img pipeline"
            return (
                False,
                f"'{profile.id}' shares cached files in {repo_dir} with {sibling_text}. "
                f"Remove {sibling_text} if you want to delete the shared repository cache.",
            )

        removed = False
        if repo_dir and repo_dir.is_dir():
            shutil.rmtree(repo_dir)
            removed = True

        records = load_model_cache_state(state_path)
        target_repo = profile.vae_id if profile.mode == "vae_encode_decode" else profile.model_id
        for pid, rec in records.items():
            rec_repo = rec.vae_id if pid.endswith("_vae") else rec.model_id
            if pid == profile.id or (removed and rec_repo == target_repo):
                rec.downloaded = False
                rec.cached = False
                rec.loadable = False
                rec.runtime_validated = False
                rec.disk_usage_bytes = 0
                rec.notes = "Removed from local cache by user."
        save_model_cache_state(records, state_path)

        msg = (
            f"Removed cached files for '{profile.id}' from {repo_dir}."
            if removed
            else f"No cached repository found on disk for '{profile.id}'."
        )
        return removed, msg
