"""Hardware, software, disk, and Hugging Face model cache detection."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry

REQUIRED_PACKAGES = [
    "torch",
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "PIL",
    "numpy",
    "scipy",
    "skimage",
    "psutil",
    "pynvml",
    "gradio",
    "yaml",
]

PACKAGE_DISTRIBUTIONS = {
    "PIL": "pillow",
    "skimage": "scikit-image",
    "yaml": "PyYAML",
    "pynvml": "nvidia-ml-py",
}


@dataclass
class ModelCacheEntry:
    """Local Hugging Face cache status for a model profile."""

    profile_id: str
    model_id: str
    vae_id: str
    cached: bool
    cache_dir: str | None
    snapshot_path: str | None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SystemCapabilities:
    """Snapshot of detected host hardware, software, and cache environment."""

    os_name: str
    os_release: str
    platform_str: str
    python_version: str
    pytorch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    gpu_count: int
    gpu_name: str | None
    gpu_compute_capability: str | None
    gpu_arch_list: list[str]
    cuda_kernel_compatible: bool
    vram_total_gb: float | None
    vram_free_gb: float | None
    vram_source: str | None
    ram_total_gb: float
    ram_available_gb: float
    cpu_count: int
    workspace_path: str
    workspace_writable: bool
    disk_total_gb: float
    disk_free_gb: float
    packages: dict[str, dict[str, Any]] = field(default_factory=dict)
    image_library_support: dict[str, bool] = field(default_factory=dict)
    model_cache: dict[str, ModelCacheEntry] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


def get_hf_hub_cache_dir() -> Path:
    """Resolve the Hugging Face Hub cache directory without triggering downloads."""
    env_hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_hub:
        return Path(env_hub).expanduser()
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def inspect_model_cache_for_profile(
    profile: ModelProfile,
    hub_cache_dir: Path | None = None,
) -> ModelCacheEntry:
    """Check whether a profile's model weights exist locally in Hugging Face cache."""
    cache_root = hub_cache_dir or get_hf_hub_cache_dir()
    repo_id = profile.vae_id if profile.mode == "vae_encode_decode" else profile.model_id
    repo_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
    if not repo_dir.is_dir():
        return ModelCacheEntry(
            profile_id=profile.id,
            model_id=profile.model_id,
            vae_id=profile.vae_id,
            cached=False,
            cache_dir=str(repo_dir),
            snapshot_path=None,
            notes="Not yet cached locally; first run will download weights.",
        )

    snapshots_dir = repo_dir / "snapshots"
    snapshots = [p for p in snapshots_dir.iterdir() if p.is_dir()] if snapshots_dir.is_dir() else []
    if not snapshots:
        return ModelCacheEntry(
            profile_id=profile.id,
            model_id=profile.model_id,
            vae_id=profile.vae_id,
            cached=False,
            cache_dir=str(repo_dir),
            snapshot_path=None,
            notes="Cache directory exists but has no complete snapshot.",
        )

    snapshot = sorted(snapshots)[-1]
    if profile.mode == "vae_encode_decode":
        target_dir = snapshot / profile.vae_subfolder if profile.vae_subfolder else snapshot
        has_config = (target_dir / "config.json").is_file()
        has_weights = any(
            (target_dir / name).exists()
            for name in (
                "diffusion_pytorch_model.safetensors",
                "diffusion_pytorch_model.bin",
                "diffusion_pytorch_model.fp16.safetensors",
            )
        )
        cached = has_config and has_weights
    else:
        has_index = (snapshot / "model_index.json").is_file()
        has_unet = (snapshot / "unet" / "config.json").is_file() and (
            any((snapshot / "unet").glob("diffusion_pytorch_model*.safetensors"))
            or any((snapshot / "unet").glob("diffusion_pytorch_model*.bin"))
        )
        has_vae = (snapshot / "vae" / "config.json").is_file() and (
            any((snapshot / "vae").glob("diffusion_pytorch_model*.safetensors"))
            or any((snapshot / "vae").glob("diffusion_pytorch_model*.bin"))
        )
        cached = has_index and has_unet and has_vae

    notes = "Cached locally and ready for offline use." if cached else "Partial snapshot found; download may resume."
    return ModelCacheEntry(
        profile_id=profile.id,
        model_id=profile.model_id,
        vae_id=profile.vae_id,
        cached=cached,
        cache_dir=str(repo_dir),
        snapshot_path=str(snapshot),
        notes=notes,
    )


def _check_packages() -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for mod_name in REQUIRED_PACKAGES:
        dist_name = PACKAGE_DISTRIBUTIONS.get(mod_name, mod_name)
        try:
            mod = importlib.import_module(mod_name)
            version = getattr(mod, "__version__", None)
            if version is None:
                try:
                    version = importlib.metadata.version(dist_name)
                except importlib.metadata.PackageNotFoundError:
                    version = "installed"
            results[mod_name] = {"installed": True, "version": str(version)}
        except Exception as exc:  # pragma: no cover - environment dependent
            results[mod_name] = {"installed": False, "version": None, "error": str(exc)}
    return results


def _check_image_support() -> dict[str, bool]:
    support = {fmt: False for fmt in ("PNG", "JPEG", "WEBP", "BMP", "TIFF")}
    try:
        from PIL import Image, features

        Image.init()
        for fmt in list(support):
            support[fmt] = fmt in Image.SAVE or fmt in Image.OPEN
        support["webp_feature"] = bool(features.check("webp"))
        support["libjpeg_turbo"] = bool(features.check("jpg"))
    except Exception:  # pragma: no cover
        pass
    return support


def _check_workspace_writable(workspace: Path) -> bool:
    try:
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=workspace, prefix=".launderlab_write_test_", delete=True):
            return True
    except OSError:
        return False


def _query_nvml_vram(device_index: int = 0) -> tuple[str | None, float | None, float | None]:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gb = 1024**3
            return gpu_name, round(mem.total / gb, 3), round(mem.free / gb, 3)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None, None, None


def detect_system_capabilities(
    workspace_dir: str | Path = "./runs",
    registry: ModelRegistry | None = None,
    hub_cache_dir: Path | None = None,
) -> SystemCapabilities:
    """Inspect local OS, Python, PyTorch, CUDA/VRAM, RAM, disk, packages, and HF cache."""
    import psutil

    ws_path = Path(workspace_dir).expanduser().resolve()
    writable = _check_workspace_writable(ws_path)
    usage_target = ws_path if ws_path.exists() else ws_path.parent
    while not usage_target.exists() and usage_target != usage_target.parent:
        usage_target = usage_target.parent
    disk = shutil.disk_usage(usage_target)

    vm = psutil.virtual_memory()
    gb = 1024**3

    packages = _check_packages()
    image_support = _check_image_support()

    pytorch_version: str | None = None
    cuda_available = False
    cuda_version: str | None = None
    gpu_count = 0
    gpu_name: str | None = None
    gpu_cc: str | None = None
    gpu_arch_list: list[str] = []
    cuda_kernel_compatible = False
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None
    vram_source: str | None = None

    try:
        import torch

        pytorch_version = torch.__version__
        cuda_version = getattr(torch.version, "cuda", None)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_count = int(torch.cuda.device_count())
            gpu_name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            gpu_cc = f"sm_{major}{minor}"
            if hasattr(torch.cuda, "get_arch_list"):
                gpu_arch_list = list(torch.cuda.get_arch_list())
            # Check kernel compatibility if arch list is populated.
            if not gpu_arch_list:
                cuda_kernel_compatible = True
            else:
                # PyTorch supports sm_XX or compute_XX (>= major.minor PTX fallback)
                supported_nums = []
                for arch in gpu_arch_list:
                    digits = arch.replace("sm_", "").replace("compute_", "")
                    if digits.isdigit():
                        supported_nums.append(int(digits))
                target_num = int(f"{major}{minor}")
                cuda_kernel_compatible = (
                    gpu_cc in gpu_arch_list
                    or f"compute_{major}{minor}" in gpu_arch_list
                    or any(a.startswith("compute_") and num <= target_num for a in gpu_arch_list for num in [int(a.replace("compute_", ""))] if a.replace("compute_", "").isdigit())
                    or (bool(supported_nums) and max(supported_nums) >= target_num)
                )

            nvml_name, nvml_tot, nvml_free = _query_nvml_vram(0)
            if nvml_tot is not None:
                vram_total_gb = nvml_tot
                vram_free_gb = nvml_free
                vram_source = "pynvml"
                if nvml_name and not gpu_name:
                    gpu_name = nvml_name
            else:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_total_gb = round(total_b / gb, 3)
                vram_free_gb = round(free_b / gb, 3)
                vram_source = "torch.cuda.mem_get_info"
    except Exception:
        pass

    reg = registry or load_model_registry()
    cache_status = {
        profile.id: inspect_model_cache_for_profile(profile, hub_cache_dir=hub_cache_dir)
        for profile in reg.list_profiles()
    }

    return SystemCapabilities(
        os_name=platform.system(),
        os_release=platform.release(),
        platform_str=platform.platform(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        pytorch_version=pytorch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        gpu_compute_capability=gpu_cc,
        gpu_arch_list=gpu_arch_list,
        cuda_kernel_compatible=cuda_kernel_compatible,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        vram_source=vram_source,
        ram_total_gb=round(vm.total / gb, 3),
        ram_available_gb=round(vm.available / gb, 3),
        cpu_count=os.cpu_count() or 1,
        workspace_path=str(ws_path),
        workspace_writable=writable,
        disk_total_gb=round(disk.total / gb, 3),
        disk_free_gb=round(disk.free / gb, 3),
        packages=packages,
        image_library_support=image_support,
        model_cache=cache_status,
    )
