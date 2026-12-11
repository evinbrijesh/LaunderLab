"""Typed model profile registry loaded from YAML configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from launderlab.errors import ConfigValidationError

VALID_MODES = {"vae_encode_decode", "img2img"}
VALID_COMPONENTS = {"vae", "img2img_pipeline"}
VALID_DTYPES = {"float16", "bfloat16", "float32"}


def default_profiles_path() -> Path:
    """Return the default path to configs/model_profiles.yaml."""
    # Check relative to package root (editable or installed with configs alongside)
    candidates = [
        Path.cwd() / "configs" / "model_profiles.yaml",
        Path(__file__).resolve().parents[3] / "configs" / "model_profiles.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[1]


@dataclass(frozen=True)
class StrengthSpec:
    """Supported strength constraints for a model profile."""

    exact: list[float] | None = None
    min_strength: float = 0.0
    max_strength: float = 1.0
    presets: list[float] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: Any) -> StrengthSpec:
        if isinstance(raw, list):
            values = [float(v) for v in raw]
            return cls(
                exact=values,
                min_strength=min(values),
                max_strength=max(values),
                presets=values,
            )
        if isinstance(raw, dict):
            exact_raw = raw.get("exact")
            exact = [float(v) for v in exact_raw] if exact_raw is not None else None
            return cls(
                exact=exact,
                min_strength=float(raw.get("min", 0.0)),
                max_strength=float(raw.get("max", 1.0)),
                presets=[float(v) for v in raw.get("presets", [])],
            )
        raise ConfigValidationError(f"Invalid supports_strengths specification: {raw!r}")

    def validate(self, strength: float, mode: str) -> None:
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ConfigValidationError(
                f"Strength must be a finite numeric value, got {strength!r}."
            )
        val = float(strength)
        if not math.isfinite(val):
            raise ConfigValidationError(
                f"Strength must be a finite number between 0.00 and 1.00, got {strength!r}."
            )
        if self.exact is not None:
            if not any(abs(val - allowed) < 1e-6 for allowed in self.exact):
                allowed_str = ", ".join(f"{v:.2f}" for v in self.exact)
                raise ConfigValidationError(
                    f"Mode '{mode}' supports exact strength(s) [{allowed_str}], got {val:.4f}."
                )
            return

        if abs(val) < 1e-9 and mode == "img2img":
            raise ConfigValidationError(
                "Strength 0.00 is handled by VAE encode-decode mode. "
                "Select that mode instead of img2img."
            )
        if val < self.min_strength - 1e-9 or val > self.max_strength + 1e-9:
            raise ConfigValidationError(
                f"Strength {val:.4f} is outside the allowed range "
                f"[{self.min_strength:.2f}, {self.max_strength:.2f}] for mode '{mode}'."
            )


@dataclass(frozen=True)
class ModelProfile:
    """Definition of one supported Stable Diffusion laundering profile."""

    id: str
    label: str
    mode: str
    model_id: str
    vae_id: str
    vae_subfolder: str | None
    component: str
    min_vram_gb: float
    recommended_vram_gb: float
    default_dtype: str
    cpu_supported: bool
    supports_strengths: StrengthSpec
    default_batch_size: int
    max_safe_batch_size: int
    experimental: bool
    requires_auth: bool
    requires_license_acceptance: bool
    license_note: str
    approx_download_size_gb: float = 0.5
    license_url: str = ""
    size_multiple: int = 8
    min_dimension: int = 64
    max_dimension: int = 2048
    recommended_max_dimension: int = 1024
    default_scheduler: str | None = None
    supports_cpu_offload: bool = False
    supports_vae_slicing: bool = True
    supports_attention_slicing: bool = False
    pinned_revision: str | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, profile_id: str, data: dict[str, Any]) -> ModelProfile:
        mode = str(data["mode"])
        if mode not in VALID_MODES:
            raise ConfigValidationError(f"Profile '{profile_id}' has unsupported mode '{mode}'.")
        component = str(data["component"])
        if component not in VALID_COMPONENTS:
            raise ConfigValidationError(
                f"Profile '{profile_id}' has unsupported component '{component}'."
            )
        default_dtype = str(data.get("default_dtype", "float16"))
        if default_dtype not in VALID_DTYPES:
            raise ConfigValidationError(
                f"Profile '{profile_id}' has unsupported dtype '{default_dtype}'."
            )
        return cls(
            id=profile_id,
            label=str(data["label"]),
            mode=mode,
            model_id=str(data["model_id"]),
            vae_id=str(data.get("vae_id") or data["model_id"]),
            vae_subfolder=data.get("vae_subfolder"),
            component=component,
            min_vram_gb=float(data["min_vram_gb"]),
            recommended_vram_gb=float(data["recommended_vram_gb"]),
            default_dtype=default_dtype,
            cpu_supported=bool(data.get("cpu_supported", False)),
            supports_strengths=StrengthSpec.from_raw(data["supports_strengths"]),
            default_batch_size=int(data.get("default_batch_size", 1)),
            max_safe_batch_size=int(data.get("max_safe_batch_size", 1)),
            experimental=bool(data.get("experimental", False)),
            requires_auth=bool(data.get("requires_auth", False)),
            requires_license_acceptance=bool(data.get("requires_license_acceptance", False)),
            license_note=str(data.get("license_note", "")),
            approx_download_size_gb=float(data.get("approx_download_size_gb", 0.5)),
            license_url=str(data.get("license_url", "")),
            size_multiple=int(data.get("size_multiple", 8)),
            min_dimension=int(data.get("min_dimension", 64)),
            max_dimension=int(data.get("max_dimension", 2048)),
            recommended_max_dimension=int(data.get("recommended_max_dimension", 1024)),
            default_scheduler=data.get("default_scheduler"),
            supports_cpu_offload=bool(data.get("supports_cpu_offload", False)),
            supports_vae_slicing=bool(data.get("supports_vae_slicing", True)),
            supports_attention_slicing=bool(data.get("supports_attention_slicing", False)),
            pinned_revision=str(data["pinned_revision"]) if data.get("pinned_revision") else None,
            notes=str(data.get("notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "mode": self.mode,
            "model_id": self.model_id,
            "vae_id": self.vae_id,
            "vae_subfolder": self.vae_subfolder,
            "component": self.component,
            "min_vram_gb": self.min_vram_gb,
            "recommended_vram_gb": self.recommended_vram_gb,
            "default_dtype": self.default_dtype,
            "cpu_supported": self.cpu_supported,
            "supports_strengths": {
                "exact": self.supports_strengths.exact,
                "min": self.supports_strengths.min_strength,
                "max": self.supports_strengths.max_strength,
                "presets": self.supports_strengths.presets,
            },
            "default_batch_size": self.default_batch_size,
            "max_safe_batch_size": self.max_safe_batch_size,
            "experimental": self.experimental,
            "requires_auth": self.requires_auth,
            "requires_license_acceptance": self.requires_license_acceptance,
            "license_note": self.license_note,
            "approx_download_size_gb": self.approx_download_size_gb,
            "license_url": self.license_url,
            "size_multiple": self.size_multiple,
            "min_dimension": self.min_dimension,
            "max_dimension": self.max_dimension,
            "recommended_max_dimension": self.recommended_max_dimension,
            "default_scheduler": self.default_scheduler,
            "supports_cpu_offload": self.supports_cpu_offload,
            "supports_vae_slicing": self.supports_vae_slicing,
            "supports_attention_slicing": self.supports_attention_slicing,
            "notes": self.notes,
        }


class ModelRegistry:
    """Container and lookup interface for configured model profiles."""

    def __init__(self, profiles: dict[str, ModelProfile], source_path: Path | None = None) -> None:
        self._profiles = profiles
        self.source_path = source_path

    def list_profiles(self, mode: str | None = None) -> list[ModelProfile]:
        profiles = list(self._profiles.values())
        if mode is not None:
            profiles = [p for p in profiles if p.mode == mode]
        return profiles

    def get(self, profile_id: str) -> ModelProfile:
        if profile_id not in self._profiles:
            available = ", ".join(self._profiles.keys())
            raise ConfigValidationError(
                f"Unknown model profile '{profile_id}'. Available profiles: {available}."
            )
        return self._profiles[profile_id]

    def __contains__(self, profile_id: str) -> bool:
        return profile_id in self._profiles

    def __len__(self) -> int:
        return len(self._profiles)


def load_model_registry(path: Path | None = None) -> ModelRegistry:
    """Load model profiles from YAML file."""
    target = path or default_profiles_path()
    if not target.is_file():
        raise ConfigValidationError(f"Model registry configuration file not found: {target}")
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, dict) or not raw_profiles:
        raise ConfigValidationError(f"No valid 'profiles' mapping found in {target}")

    profiles: dict[str, ModelProfile] = {}
    for profile_id, profile_data in raw_profiles.items():
        if not isinstance(profile_data, dict):
            raise ConfigValidationError(f"Invalid profile entry for '{profile_id}' in {target}")
        profiles[str(profile_id)] = ModelProfile.from_dict(str(profile_id), profile_data)
    return ModelRegistry(profiles, source_path=target)
