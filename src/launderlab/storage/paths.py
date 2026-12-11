"""OS-appropriate persistent directory layout for LaunderLab."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def atomic_replace(
    src: str | Path,
    dst: str | Path,
    *,
    retries: int = 5,
    initial_delay_s: float = 0.05,
) -> None:
    """Atomically replace dst with src, retrying briefly on transient Windows lock errors."""
    src_str = str(src)
    dst_str = str(dst)
    delay = initial_delay_s
    for attempt in range(retries):
        try:
            os.replace(src_str, dst_str)
            return
        except OSError as exc:
            transient = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32, 33)
            if not transient or attempt >= retries - 1:
                raise
            time.sleep(delay)
            delay *= 2.0


def default_config_dir() -> Path:
    """Return user configuration directory (outside repository and virtualenv)."""
    env_cfg = os.environ.get("LAUNDERLAB_CONFIG_DIR")
    if env_cfg:
        return Path(env_cfg).expanduser().resolve()
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        return base / "LaunderLab"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LaunderLab"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg).expanduser() if xdg_cfg else (Path.home() / ".config")
    return base / "launderlab"


def default_data_root() -> Path:
    """Return OS-appropriate persistent local data root for models, jobs, outputs, and logs."""
    env_root = os.environ.get("LAUNDERLAB_DATA_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    if sys.platform.startswith("win"):
        local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return local_app / "LaunderLab"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "LaunderLab"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return base / "launderlab"


def default_model_cache_dir(data_root: Path | None = None) -> Path:
    """Resolve persistent Hugging Face Hub model cache directory."""
    env_cache = os.environ.get("LAUNDERLAB_MODEL_CACHE") or os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return Path(env_cache).expanduser().resolve()
    env_hf_home = os.environ.get("HF_HOME")
    if env_hf_home:
        return (Path(env_hf_home).expanduser() / "hub").resolve()
    hf_default = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_default.exists():
        return hf_default
    if data_root is not None:
        return data_root / "models" / "huggingface"
    return hf_default


@dataclass(frozen=True)
class StoragePaths:
    """Resolved persistent directories for LaunderLab."""

    data_root: Path
    models_dir: Path
    model_cache_dir: Path
    jobs_dir: Path
    outputs_dir: Path
    cache_dir: Path
    logs_dir: Path
    tmp_dir: Path
    setup_json_path: Path
    app_state_path: Path
    model_state_path: Path

    def to_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in asdict(self).items()}


def _read_configured_roots() -> tuple[str | None, str | None]:
    """Read optional configured data_root/model_cache_dir pointer from settings.yaml."""
    import yaml

    settings_file = default_config_dir() / "settings.yaml"
    if not settings_file.is_file():
        return None, None
    try:
        raw = yaml.safe_load(settings_file.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return None, None
        dr = raw.get("data_root")
        mc = raw.get("model_cache_dir")
        return (str(dr) if dr else None), (str(mc) if mc else None)
    except Exception:
        return None, None


def _read_setup_model_cache(data_root: Path) -> str | None:
    setup_path = data_root / "setup.json"
    if not setup_path.is_file():
        return None
    try:
        raw: dict[str, Any] = json.loads(setup_path.read_text(encoding="utf-8"))
        mc = raw.get("model_cache_dir")
        return str(mc) if mc else None
    except Exception:
        return None


def resolve_storage_paths(
    *,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
) -> StoragePaths:
    """Resolve persistent StoragePaths honoring explicit arguments, env vars, and settings."""
    cfg_root, cfg_cache = _read_configured_roots()
    env_root = os.environ.get("LAUNDERLAB_DATA_ROOT")

    if data_root is not None:
        root = Path(data_root).expanduser().resolve()
    elif env_root:
        root = Path(env_root).expanduser().resolve()
    elif cfg_root:
        root = Path(cfg_root).expanduser().resolve()
    else:
        root = default_data_root().resolve()

    env_cache = (
        os.environ.get("LAUNDERLAB_MODEL_CACHE")
        or os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
    )
    env_hf_home = os.environ.get("HF_HOME")

    if model_cache_dir is not None:
        cache_root = Path(model_cache_dir).expanduser().resolve()
    elif env_cache:
        cache_root = Path(env_cache).expanduser().resolve()
    elif env_hf_home:
        cache_root = (Path(env_hf_home).expanduser() / "hub").resolve()
    else:
        setup_cache = _read_setup_model_cache(root)
        chosen = cfg_cache or setup_cache
        cache_root = (
            Path(chosen).expanduser().resolve()
            if chosen
            else default_model_cache_dir(root)
        )

    return StoragePaths(
        data_root=root,
        models_dir=root / "models",
        model_cache_dir=cache_root,
        jobs_dir=root / "jobs",
        outputs_dir=root / "outputs",
        cache_dir=root / "cache",
        logs_dir=root / "logs",
        tmp_dir=root / "tmp",
        setup_json_path=root / "setup.json",
        app_state_path=root / "app_state.json",
        model_state_path=root / "models" / "model_cache_state.json",
    )


def ensure_storage_dirs(paths: StoragePaths) -> StoragePaths:
    """Create persistent storage subdirectories safely."""
    for directory in (
        paths.data_root,
        paths.models_dir,
        paths.model_cache_dir,
        paths.jobs_dir,
        paths.outputs_dir,
        paths.cache_dir,
        paths.logs_dir,
        paths.tmp_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    return paths
