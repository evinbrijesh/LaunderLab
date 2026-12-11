"""Persistent first-run setup state saved in setup.json."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from launderlab import __version__
from launderlab.hardware.detector import SystemCapabilities
from launderlab.storage.paths import atomic_replace


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class SetupState:
    """Persistent record of completed first-run setup and hardware fingerprint."""

    setup_version: int = 1
    completed: bool = False
    completed_at: str | None = None
    skipped_downloads: bool = False
    app_version: str = __version__
    data_root: str = ""
    model_cache_dir: str = ""
    gpu: str | None = None
    vram_gb: float | None = None
    cuda_available: bool = False
    pytorch_version: str | None = None
    selected_profiles: list[str] = field(default_factory=list)
    downloaded_profiles: list[str] = field(default_factory=list)
    validated_profiles: list[str] = field(default_factory=list)
    accepted_licenses: list[str] = field(default_factory=list)
    last_hardware_scan: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SetupState:
        return cls(
            setup_version=int(data.get("setup_version", 1)),
            completed=bool(data.get("completed", False)),
            completed_at=data.get("completed_at"),
            skipped_downloads=bool(data.get("skipped_downloads", False)),
            app_version=str(data.get("app_version", __version__)),
            data_root=str(data.get("data_root", "")),
            model_cache_dir=str(data.get("model_cache_dir", "")),
            gpu=data.get("gpu"),
            vram_gb=float(data["vram_gb"]) if data.get("vram_gb") is not None else None,
            cuda_available=bool(data.get("cuda_available", False)),
            pytorch_version=data.get("pytorch_version"),
            selected_profiles=list(data.get("selected_profiles") or []),
            downloaded_profiles=list(data.get("downloaded_profiles") or []),
            validated_profiles=list(data.get("validated_profiles") or []),
            accepted_licenses=list(data.get("accepted_licenses") or []),
            last_hardware_scan=str(data.get("last_hardware_scan", _utc_now())),
        )


def load_setup_state(path: Path) -> SetupState | None:
    """Load persistent setup.json if present and valid."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return SetupState.from_dict(raw)
    except Exception:
        return None


def save_setup_state(state: SetupState, path: Path) -> Path:
    """Atomically write setup.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(state.to_dict(), handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(tmp, path)
    return path


def hardware_signature_changed(
    previous: SetupState,
    current: SystemCapabilities,
) -> tuple[bool, list[str]]:
    """Detect whether GPU, VRAM, CUDA availability, or PyTorch version changed."""
    reasons: list[str] = []
    if previous.cuda_available != current.cuda_available:
        reasons.append(f"CUDA availability changed ({previous.cuda_available} -> {current.cuda_available})")
    if (previous.gpu or None) != (current.gpu_name or None):
        reasons.append(f"GPU changed ({previous.gpu} -> {current.gpu_name})")
    if previous.pytorch_version != current.pytorch_version:
        reasons.append(f"PyTorch changed ({previous.pytorch_version} -> {current.pytorch_version})")
    if previous.vram_gb is not None and current.vram_total_gb is not None:
        if abs(previous.vram_gb - current.vram_total_gb) > 0.25:
            reasons.append(f"VRAM changed ({previous.vram_gb:.2f} GB -> {current.vram_total_gb:.2f} GB)")
    elif (previous.vram_gb is None) != (current.vram_total_gb is None):
        reasons.append("VRAM availability changed")
    return bool(reasons), reasons
