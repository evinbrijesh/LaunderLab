"""Resumable, lock-protected Hugging Face model downloader and file verifier."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from launderlab.errors import InsufficientDiskSpaceError, SetupError
from launderlab.hardware.detector import inspect_model_cache_for_profile
from launderlab.models.registry import ModelProfile
from launderlab.storage.locks import ResourceLock
from launderlab.storage.model_cache import compute_directory_size_bytes


@dataclass(frozen=True)
class DownloadResult:
    """Result of downloading and verifying one profile's model weights."""

    profile_id: str
    model_id: str
    repo_id: str
    snapshot_path: str
    revision: str | None
    already_cached: bool
    bytes_on_disk: int
    verified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pick_component_weight_files(
    comp_dir: Path,
    stem_prefix: str,
    *,
    allow_pickle_weights: bool = False,
) -> list[Path]:
    """Select canonical weight files for one component directory without duplicate formats."""
    safetensors_std = sorted(
        p
        for p in comp_dir.glob(f"{stem_prefix}*.safetensors")
        if p.is_file() and ".fp16." not in p.name
    )
    if safetensors_std:
        return safetensors_std
    safetensors_fp16 = sorted(p for p in comp_dir.glob(f"{stem_prefix}*.safetensors") if p.is_file())
    if safetensors_fp16:
        return safetensors_fp16
    if not allow_pickle_weights:
        return []
    bin_std = sorted(
        p
        for p in comp_dir.glob(f"{stem_prefix}*.bin")
        if p.is_file() and ".fp16." not in p.name
    )
    if bin_std:
        return bin_std
    return sorted(p for p in comp_dir.glob(f"{stem_prefix}*.bin") if p.is_file())


def collect_required_profile_files(
    profile: ModelProfile,
    snapshot_dir: Path,
    *,
    allow_pickle_weights: bool = False,
) -> list[Path]:
    """Return ordered list of required files inside a snapshot for export/verification."""
    collected: list[Path] = []
    if profile.mode == "vae_encode_decode":
        target = snapshot_dir / profile.vae_subfolder if profile.vae_subfolder else snapshot_dir
        cfg = target / "config.json"
        if cfg.is_file():
            collected.append(cfg)
        collected.extend(
            _pick_component_weight_files(
                target, "diffusion_pytorch_model", allow_pickle_weights=allow_pickle_weights
            )
        )
        return collected

    import json

    idx_path = snapshot_dir / "model_index.json"
    if not idx_path.is_file():
        return []
    collected.append(idx_path)
    try:
        idx_raw = json.loads(idx_path.read_text(encoding="utf-8"))
        idx_data = idx_raw if isinstance(idx_raw, dict) else {}
    except Exception:
        idx_data = {}

    for comp in ("vae", "unet"):
        comp_dir = snapshot_dir / comp
        if comp_dir.is_dir():
            cfg = comp_dir / "config.json"
            if cfg.is_file():
                collected.append(cfg)
            collected.extend(
                _pick_component_weight_files(
                    comp_dir, "diffusion_pytorch_model", allow_pickle_weights=allow_pickle_weights
                )
            )

    sched_dir = snapshot_dir / "scheduler"
    if sched_dir.is_dir():
        collected.extend(sorted(p for p in sched_dir.glob("*.json") if p.is_file()))

    text_encoders = ["text_encoder"]
    if isinstance(idx_data.get("text_encoder_2"), list) and any(idx_data["text_encoder_2"]):
        text_encoders.append("text_encoder_2")
    for te in text_encoders:
        te_dir = snapshot_dir / te
        if te_dir.is_dir():
            cfg = te_dir / "config.json"
            if cfg.is_file():
                collected.append(cfg)
            weights = _pick_component_weight_files(
                te_dir, "model", allow_pickle_weights=allow_pickle_weights
            )
            if not weights:
                weights = _pick_component_weight_files(
                    te_dir, "pytorch_model", allow_pickle_weights=allow_pickle_weights
                )
            collected.extend(weights)

    tokenizers = ["tokenizer"]
    if isinstance(idx_data.get("tokenizer_2"), list) and any(idx_data["tokenizer_2"]):
        tokenizers.append("tokenizer_2")
    for tok in tokenizers:
        tok_dir = snapshot_dir / tok
        if tok_dir.is_dir():
            collected.extend(
                sorted(
                    p
                    for p in tok_dir.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in {".json", ".txt", ".model", ".vocab"}
                )
            )

    fe_dir = snapshot_dir / "feature_extractor"
    if fe_dir.is_dir():
        collected.extend(sorted(p for p in fe_dir.glob("*.json") if p.is_file()))

    # Deduplicate preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in collected:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def verify_required_model_files(
    profile: ModelProfile,
    snapshot_dir: Path,
    *,
    allow_pickle_weights: bool = False,
) -> tuple[bool, list[str]]:
    """Verify that all required configuration and weight files exist in a snapshot."""
    missing: list[str] = []
    if profile.mode == "vae_encode_decode":
        target = snapshot_dir / profile.vae_subfolder if profile.vae_subfolder else snapshot_dir
        if not (target / "config.json").is_file():
            missing.append(f"{target}/config.json")
        if not _pick_component_weight_files(
            target, "diffusion_pytorch_model", allow_pickle_weights=allow_pickle_weights
        ):
            missing.append(f"{target}/diffusion_pytorch_model.safetensors")
        return len(missing) == 0, missing

    import json

    idx_path = snapshot_dir / "model_index.json"
    if not idx_path.is_file():
        missing.append("model_index.json")
        return False, missing
    try:
        idx_raw = json.loads(idx_path.read_text(encoding="utf-8"))
        if not isinstance(idx_raw, dict):
            missing.append("model_index.json (invalid JSON object)")
            return False, missing
    except Exception:
        missing.append("model_index.json (unreadable JSON)")
        return False, missing

    for sub in ("vae", "unet"):
        sub_dir = snapshot_dir / sub
        if not sub_dir.is_dir():
            missing.append(f"{sub}/")
            continue
        if not (sub_dir / "config.json").is_file():
            missing.append(f"{sub}/config.json")
        if not _pick_component_weight_files(
            sub_dir, "diffusion_pytorch_model", allow_pickle_weights=allow_pickle_weights
        ):
            missing.append(f"{sub}/diffusion_pytorch_model.safetensors")

    sched_dir = snapshot_dir / "scheduler"
    if not sched_dir.is_dir() or not (sched_dir / "scheduler_config.json").is_file():
        missing.append("scheduler/scheduler_config.json")

    te_list = ["text_encoder"]
    if isinstance(idx_raw.get("text_encoder_2"), list) and any(idx_raw["text_encoder_2"]):
        te_list.append("text_encoder_2")
    for te in te_list:
        te_dir = snapshot_dir / te
        if not te_dir.is_dir():
            missing.append(f"{te}/")
            continue
        if not (te_dir / "config.json").is_file():
            missing.append(f"{te}/config.json")
        if not (
            _pick_component_weight_files(te_dir, "model", allow_pickle_weights=allow_pickle_weights)
            or _pick_component_weight_files(
                te_dir, "pytorch_model", allow_pickle_weights=allow_pickle_weights
            )
        ):
            missing.append(f"{te}/model.safetensors")

    tok_list = ["tokenizer"]
    if isinstance(idx_raw.get("tokenizer_2"), list) and any(idx_raw["tokenizer_2"]):
        tok_list.append("tokenizer_2")
    for tok in tok_list:
        tok_dir = snapshot_dir / tok
        if not tok_dir.is_dir():
            missing.append(f"{tok}/")
            continue
        if not any(
            (tok_dir / fname).is_file()
            for fname in ("tokenizer_config.json", "vocab.json", "tokenizer.json", "spiece.model")
        ):
            missing.append(f"{tok}/tokenizer_config.json")

    return len(missing) == 0, missing


def _allow_patterns_for_profile(
    profile: ModelProfile,
    *,
    allow_pickle_weights: bool = False,
) -> list[str] | None:
    if profile.mode == "vae_encode_decode":
        sub = f"{profile.vae_subfolder.strip('/')}/" if profile.vae_subfolder else ""
        patterns = [f"{sub}config.json", f"{sub}diffusion_pytorch_model*.safetensors"]
        if allow_pickle_weights:
            patterns.append(f"{sub}diffusion_pytorch_model*.bin")
        return patterns

    # Skip legacy safety_checker & non-PyTorch weights for img2img pipelines.
    return [
        "model_index.json",
        "vae/*",
        "unet/*",
        "scheduler/*",
        "text_encoder/*",
        "text_encoder_2/*",
        "tokenizer/*",
        "tokenizer_2/*",
        "feature_extractor/*",
    ]


def download_profile_weights(
    profile: ModelProfile,
    *,
    model_cache_dir: Path,
    models_dir: Path,
    allow_pickle_weights: bool = False,
    progress_callback: Callable[[str, str], None] | None = None,
    snapshot_download_fn: Callable[..., str] | None = None,
) -> DownloadResult:
    """Download (or resume) model files into persistent cache under lock protection."""
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    existing = inspect_model_cache_for_profile(
        profile,
        hub_cache_dir=model_cache_dir,
        allow_pickle_weights=allow_pickle_weights,
    )
    if existing.cached and existing.snapshot_path:
        snap = Path(existing.snapshot_path)
        ok, _ = verify_required_model_files(
            profile,
            snap,
            allow_pickle_weights=allow_pickle_weights,
        )
        if ok:
            if progress_callback:
                progress_callback(profile.id, f"Already cached at {snap}")
            return DownloadResult(
                profile_id=profile.id,
                model_id=profile.model_id,
                repo_id=profile.vae_id if profile.mode == "vae_encode_decode" else profile.model_id,
                snapshot_path=str(snap),
                revision=snap.name,
                already_cached=True,
                bytes_on_disk=compute_directory_size_bytes(snap),
                verified=True,
            )

    required_bytes = int(profile.approx_download_size_gb * (1024**3) * 1.2)
    free_bytes = shutil.disk_usage(model_cache_dir).free
    if free_bytes < required_bytes:
        raise InsufficientDiskSpaceError(
            f"Downloading '{profile.id}' needs approximately {required_bytes / (1024**3):.1f} GB "
            f"of free disk space in {model_cache_dir}, but only {free_bytes / (1024**3):.1f} GB is available."
        )

    repo_id = profile.vae_id if profile.mode == "vae_encode_decode" else profile.model_id
    lock_path = models_dir / ".download.lock"

    with ResourceLock(lock_path, resource=f"model_download:{profile.id}"):
        if progress_callback:
            progress_callback(profile.id, f"Downloading {repo_id} into {model_cache_dir}...")

        if snapshot_download_fn is None:
            from huggingface_hub import snapshot_download

            dl_fn: Callable[..., str] = snapshot_download
        else:
            dl_fn = snapshot_download_fn

        ignore_list = [
            "*.ckpt",
            "*.onnx*",
            "*.msgpack",
            "*.h5",
            "*.ot",
            "flax*",
            "*.fp16.safetensors",
            "*.fp16.bin",
        ]
        if not allow_pickle_weights:
            ignore_list.append("*.bin")
        dl_kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "cache_dir": str(model_cache_dir),
            "allow_patterns": _allow_patterns_for_profile(
                profile, allow_pickle_weights=allow_pickle_weights
            ),
            "ignore_patterns": ignore_list,
        }
        if profile.pinned_revision:
            dl_kwargs["revision"] = profile.pinned_revision

        try:
            snap_dir_str = dl_fn(**dl_kwargs)
        except Exception as exc:
            raise SetupError(
                f"Failed downloading '{profile.id}' ({repo_id}): {exc}. "
                "Partial files are kept in cache so you can re-run setup to resume."
            ) from exc

        snap_dir = Path(snap_dir_str)
        ok, missing = verify_required_model_files(profile, snap_dir)
        if not ok:
            raise SetupError(
                f"Download for '{profile.id}' finished, but required files are missing: {missing}"
            )

        if progress_callback:
            progress_callback(profile.id, f"Downloaded and verified files for {profile.id}.")

        return DownloadResult(
            profile_id=profile.id,
            model_id=profile.model_id,
            repo_id=repo_id,
            snapshot_path=str(snap_dir),
            revision=snap_dir.name,
            already_cached=False,
            bytes_on_disk=compute_directory_size_bytes(snap_dir),
            verified=True,
        )
