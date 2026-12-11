"""Job configuration, semantic classification, and workspace settings."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from launderlab.errors import ConfigValidationError
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.storage.paths import (
    default_config_dir,
    default_data_root,
    default_model_cache_dir,
    resolve_storage_paths,
)

VALID_SEED_POLICIES = {"derived", "fixed"}
VALID_LATENT_MODES = {"mean", "sample"}
VALID_DTYPE_SETTINGS = {"auto", "float16", "bfloat16", "float32"}
VALID_DEVICE_SETTINGS = {"auto", "cuda", "cpu"}
VALID_IMAGE_POLICIES = {"pad_to_multiple_of_8", "center_crop", "resize"}
VALID_OUTPUT_FORMATS = {"png", "jpg", "jpeg", "webp"}
VALID_INTERPOLATIONS = {"lanczos", "bilinear", "bicubic", "nearest"}
SUPPORTED_SCHEDULERS = {
    "DDIMScheduler",
    "EulerDiscreteScheduler",
    "DPMSolverMultistepScheduler",
    "PNDMScheduler",
    "LMSDiscreteScheduler",
}


def classify_strength_band(mode: str, strength: float) -> str:
    """Map laundering mode and strength into forensic research class labels."""
    if mode == "vae_encode_decode" or abs(strength) < 1e-9:
        return "laundered_s0"
    if strength <= 0.10 + 1e-9:
        return "laundered_low"
    if strength <= 0.20 + 1e-9:
        return "laundered_medium"
    if strength <= 0.50 + 1e-9:
        return "edited_stress"
    return "high_strength"


@dataclass
class PostprocessConfig:
    """Optional post-processing pipeline applied after laundering."""

    enabled: bool = False
    resize_scale: float | None = None
    resize_interpolation: str = "lanczos"
    jpeg_quality: int | None = None
    blur_radius: float | None = None
    output_format: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PostprocessConfig:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            resize_scale=float(data["resize_scale"])
            if data.get("resize_scale") is not None
            else None,
            resize_interpolation=str(data.get("resize_interpolation") or "lanczos").lower(),
            jpeg_quality=int(data["jpeg_quality"])
            if data.get("jpeg_quality") is not None
            else None,
            blur_radius=float(data["blur_radius"]) if data.get("blur_radius") is not None else None,
            output_format=str(data["output_format"]).lower()
            if data.get("output_format") is not None
            else None,
        )

    def validate(self) -> None:
        if not self.enabled:
            return
        if self.resize_interpolation not in VALID_INTERPOLATIONS:
            raise ConfigValidationError(
                f"Unsupported resize interpolation '{self.resize_interpolation}'. "
                f"Choose from {sorted(VALID_INTERPOLATIONS)}."
            )
        if self.resize_scale is not None and not (0.05 <= self.resize_scale <= 4.0):
            raise ConfigValidationError(
                f"Postprocess resize_scale must be between 0.05 and 4.0, got {self.resize_scale}."
            )
        if self.jpeg_quality is not None and not (1 <= self.jpeg_quality <= 100):
            raise ConfigValidationError(
                f"Postprocess jpeg_quality must be between 1 and 100, got {self.jpeg_quality}."
            )
        if self.blur_radius is not None and not (0.0 < self.blur_radius <= 25.0):
            raise ConfigValidationError(
                f"Postprocess blur_radius must be in (0.0, 25.0], got {self.blur_radius}."
            )
        if self.output_format is not None and self.output_format not in VALID_OUTPUT_FORMATS:
            raise ConfigValidationError(
                f"Unsupported postprocess output_format '{self.output_format}'."
            )
        if (
            self.resize_scale is None
            and self.jpeg_quality is None
            and self.blur_radius is None
            and self.output_format is None
        ):
            raise ConfigValidationError(
                "Post-processing is enabled, but no operations (resize, JPEG, blur, or format) were specified."
            )


@dataclass
class AppSettings:
    """Global application workspace and safety settings."""

    data_root: str = field(default_factory=lambda: str(default_data_root()))
    model_cache_dir: str = field(default_factory=lambda: str(default_model_cache_dir()))
    workspace_dir: str = field(default_factory=lambda: str(default_data_root() / "jobs"))
    max_archive_size_mb: int = 2048
    max_extracted_size_mb: int = 8192
    max_image_pixels: int = 89_478_485
    temp_retention_hours: int = 24
    allow_risky_overrides: bool = False
    default_host: str = "127.0.0.1"
    default_port: int = 7860
    export_diagnostic_diff: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AppSettings:
        if not data:
            return cls()
        root_val = str(data.get("data_root") or default_data_root())
        cache_val = str(data.get("model_cache_dir") or default_model_cache_dir(Path(root_val)))
        ws_val = str(data.get("workspace_dir") or (Path(root_val) / "jobs"))
        return cls(
            data_root=root_val,
            model_cache_dir=cache_val,
            workspace_dir=ws_val,
            max_archive_size_mb=int(data.get("max_archive_size_mb", 2048)),
            max_extracted_size_mb=int(data.get("max_extracted_size_mb", 8192)),
            max_image_pixels=int(data.get("max_image_pixels", 89_478_485)),
            temp_retention_hours=int(data.get("temp_retention_hours", 24)),
            allow_risky_overrides=bool(data.get("allow_risky_overrides", False)),
            default_host=str(data.get("default_host", "127.0.0.1")),
            default_port=int(data.get("default_port", 7860)),
            export_diagnostic_diff=bool(data.get("export_diagnostic_diff", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_settings_path() -> Path:
    """Return user-local settings path."""
    return default_config_dir() / "settings.yaml"


def load_app_settings(path: Path | None = None) -> AppSettings:
    target = path or default_settings_path()
    data: dict[str, Any] = {}
    if target.is_file():
        loaded = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            data = loaded

    settings = AppSettings.from_dict(data) if data else AppSettings()
    resolved = resolve_storage_paths()

    env_root = os.environ.get("LAUNDERLAB_DATA_ROOT")
    if env_root or not data.get("data_root"):
        settings.data_root = str(resolved.data_root)
        if not data.get("workspace_dir"):
            settings.workspace_dir = str(resolved.jobs_dir)

    env_cache = (
        os.environ.get("LAUNDERLAB_MODEL_CACHE")
        or os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or os.environ.get("HF_HOME")
    )
    if env_cache or not data.get("model_cache_dir"):
        settings.model_cache_dir = str(resolved.model_cache_dir)

    return settings


def save_app_settings(settings: AppSettings, path: Path | None = None) -> Path:
    target = path or default_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(settings.to_dict(), sort_keys=False), encoding="utf-8")
    return target


@dataclass
class JobConfig:
    """Complete typed configuration for one LaunderLab dataset job."""

    input_zip: str
    output_dir: str
    profile: str = "sd15_vae"
    mode: str = "vae_encode_decode"
    strength: float = 0.0
    inference_steps: int = 20
    scheduler: str | None = None
    seed_policy: str = "derived"
    job_seed: int = 12345
    latent_mode: str = "mean"
    dtype: str = "float16"
    device: str = "auto"
    batch_size: int = 1
    image_policy: str = "pad_to_multiple_of_8"
    output_format: str = "png"
    jpeg_quality: int | None = None
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    resume: bool = True
    enable_cpu_offload: bool | None = None
    enable_vae_slicing: bool = True
    enable_attention_slicing: bool = True
    checkpoint_revision: str | None = None
    allow_risky_override: bool = False
    export_diagnostic_diff: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobConfig:
        if "input_zip" not in data or "output_dir" not in data:
            raise ConfigValidationError("Job configuration requires 'input_zip' and 'output_dir'.")
        raw_strength = data.get("strength", 0.0)
        if isinstance(raw_strength, bool) or raw_strength is None:
            raise ConfigValidationError(
                f"Strength must be a finite numeric value, got {raw_strength!r}."
            )
        try:
            parsed_strength = float(raw_strength)
        except (TypeError, ValueError) as exc:
            raise ConfigValidationError(
                f"Strength must be a finite numeric value, got {raw_strength!r}."
            ) from exc
        return cls(
            input_zip=str(data["input_zip"]),
            output_dir=str(data["output_dir"]),
            profile=str(data.get("profile", "sd15_vae")),
            mode=str(data.get("mode", "vae_encode_decode")),
            strength=parsed_strength,
            inference_steps=int(data.get("inference_steps", 20)),
            scheduler=str(data["scheduler"]) if data.get("scheduler") is not None else None,
            seed_policy=str(data.get("seed_policy", "derived")).lower(),
            job_seed=int(data.get("job_seed", 12345)),
            latent_mode=str(data.get("latent_mode", "mean")).lower(),
            dtype=str(data.get("dtype", "float16")).lower(),
            device=str(data.get("device", "auto")).lower(),
            batch_size=int(data.get("batch_size", 1)),
            image_policy=str(data.get("image_policy", "pad_to_multiple_of_8")),
            output_format=str(data.get("output_format", "png")).lower(),
            jpeg_quality=int(data["jpeg_quality"])
            if data.get("jpeg_quality") is not None
            else None,
            postprocess=PostprocessConfig.from_dict(data.get("postprocess")),
            resume=bool(data.get("resume", True)),
            enable_cpu_offload=bool(data["enable_cpu_offload"])
            if data.get("enable_cpu_offload") is not None
            else None,
            enable_vae_slicing=bool(data.get("enable_vae_slicing", True)),
            enable_attention_slicing=bool(data.get("enable_attention_slicing", True)),
            checkpoint_revision=str(data["checkpoint_revision"])
            if data.get("checkpoint_revision") is not None
            else None,
            allow_risky_override=bool(data.get("allow_risky_override", False)),
            export_diagnostic_diff=bool(data.get("export_diagnostic_diff", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self, registry: ModelRegistry | None = None) -> ModelProfile:
        """Validate all job configuration invariants against the model registry."""
        reg = registry or load_model_registry()
        profile = reg.get(self.profile)

        if self.mode not in {"vae_encode_decode", "img2img"}:
            raise ConfigValidationError(
                f"Unsupported mode '{self.mode}'. Use 'vae_encode_decode' or 'img2img'."
            )
        if isinstance(self.strength, bool) or not isinstance(self.strength, (int, float)):
            raise ConfigValidationError(
                f"Strength must be a finite numeric value, got {self.strength!r}."
            )
        self.strength = float(self.strength)
        if not math.isfinite(self.strength):
            raise ConfigValidationError(
                f"Strength must be a finite number between 0.00 and 1.00, got {self.strength!r}."
            )
        if profile.mode != self.mode:
            if self.mode == "img2img" and abs(self.strength) < 1e-9:
                raise ConfigValidationError(
                    "Strength 0.00 is handled by VAE encode-decode mode. "
                    "Select that mode instead of img2img."
                )
            raise ConfigValidationError(
                f"Profile '{profile.id}' uses mode '{profile.mode}', which does not match "
                f"configured mode '{self.mode}'."
            )

        if self.mode == "img2img" and abs(self.strength) < 1e-9:
            raise ConfigValidationError(
                "Strength 0.00 is handled by VAE encode-decode mode. "
                "Select that mode instead of img2img."
            )

        profile.supports_strengths.validate(self.strength, self.mode)

        if self.mode == "img2img":
            if self.inference_steps < 1 or self.inference_steps > 200:
                raise ConfigValidationError(
                    f"inference_steps must be between 1 and 200 for img2img, got {self.inference_steps}."
                )
            effective_steps = int(self.inference_steps * self.strength)
            if effective_steps < 1:
                min_steps = max(1, int(round(1.0 / max(self.strength, 1e-4))) + 1)
                raise ConfigValidationError(
                    f"With strength={self.strength:.2f} and inference_steps={self.inference_steps}, "
                    f"effective denoising steps would be 0. Increase inference_steps to at least {min_steps}."
                )
            if self.scheduler is not None and self.scheduler not in SUPPORTED_SCHEDULERS:
                raise ConfigValidationError(
                    f"Unsupported scheduler '{self.scheduler}'. Choose from {sorted(SUPPORTED_SCHEDULERS)}."
                )

        if self.seed_policy not in VALID_SEED_POLICIES:
            raise ConfigValidationError(
                f"Invalid seed_policy '{self.seed_policy}'. Choose from {sorted(VALID_SEED_POLICIES)}."
            )
        if self.latent_mode not in VALID_LATENT_MODES:
            raise ConfigValidationError(
                f"Invalid latent_mode '{self.latent_mode}'. Choose from {sorted(VALID_LATENT_MODES)}."
            )
        if self.dtype not in VALID_DTYPE_SETTINGS:
            raise ConfigValidationError(
                f"Invalid dtype '{self.dtype}'. Choose from {sorted(VALID_DTYPE_SETTINGS)}."
            )
        if self.device not in VALID_DEVICE_SETTINGS:
            raise ConfigValidationError(
                f"Invalid device '{self.device}'. Choose from {sorted(VALID_DEVICE_SETTINGS)}."
            )
        if self.batch_size < 1 or self.batch_size > 16:
            raise ConfigValidationError(
                f"batch_size must be between 1 and 16, got {self.batch_size}."
            )
        if self.image_policy not in VALID_IMAGE_POLICIES:
            raise ConfigValidationError(
                f"Invalid image_policy '{self.image_policy}'. Choose from {sorted(VALID_IMAGE_POLICIES)}."
            )
        if self.output_format not in VALID_OUTPUT_FORMATS:
            raise ConfigValidationError(
                f"Invalid output_format '{self.output_format}'. Choose from {sorted(VALID_OUTPUT_FORMATS)}."
            )
        if (
            self.output_format in {"jpg", "jpeg", "webp"}
            and self.jpeg_quality is not None
            and not (1 <= self.jpeg_quality <= 100)
        ):
            raise ConfigValidationError(
                f"jpeg_quality must be between 1 and 100, got {self.jpeg_quality}."
            )

        self.postprocess.validate()
        return profile


def load_job_config(path: Path, registry: ModelRegistry | None = None) -> JobConfig:
    """Load and validate a JobConfig from YAML."""
    if not path.is_file():
        raise ConfigValidationError(f"Job configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Expected YAML mapping in {path}")
    cfg = JobConfig.from_dict(raw)
    cfg.validate(registry=registry)
    return cfg


def save_job_config(config: JobConfig, path: Path) -> Path:
    """Write a JobConfig atomically to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".yaml.tmp")
    tmp_path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    tmp_path.replace(path)
    return path
