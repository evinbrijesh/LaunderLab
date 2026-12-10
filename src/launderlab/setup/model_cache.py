"""Setup-facing model readiness view separating compatibility, availability, and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from launderlab.hardware.capability import CapabilityResult
from launderlab.models.registry import ModelProfile
from launderlab.storage.model_cache import ModelCacheRecord


@dataclass(frozen=True)
class ModelReadinessRow:
    """Unified view distinguishing hardware compatibility, download/cache, and runtime validation."""

    profile_id: str
    label: str
    mode: str
    model_id: str
    approx_download_size_gb: float
    disk_usage_gb: float
    hardware_status: str
    hardware_compatible: bool
    downloaded: bool
    cached: bool
    loadable: bool
    runtime_validated: bool
    readiness_summary: str
    recommendation: str
    reason: str
    license_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _derive_readiness_summary(cap: CapabilityResult, rec: ModelCacheRecord) -> str:
    if cap.is_blocked:
        return "Blocked"
    if rec.runtime_validated:
        return "Ready (runtime-validated)"
    if rec.loadable:
        return "Loadable (dry-run pending)"
    if rec.cached:
        return "Cached (validation pending)"
    return "Available after download"


def build_model_readiness_table(
    profiles: list[ModelProfile],
    capabilities: dict[str, CapabilityResult],
    cache_records: dict[str, ModelCacheRecord],
    recommendations: dict[str, str],
) -> list[ModelReadinessRow]:
    """Assemble full setup & management readiness rows across all profiles."""
    rows: list[ModelReadinessRow] = []
    for prof in profiles:
        cap = capabilities[prof.id]
        rec = cache_records.get(prof.id) or ModelCacheRecord(
            profile=prof.id,
            model_id=prof.model_id,
            vae_id=prof.vae_id,
            approx_download_size_gb=prof.approx_download_size_gb,
        )
        rows.append(
            ModelReadinessRow(
                profile_id=prof.id,
                label=prof.label,
                mode=prof.mode,
                model_id=prof.model_id,
                approx_download_size_gb=prof.approx_download_size_gb,
                disk_usage_gb=round(rec.disk_usage_bytes / (1024**3), 3),
                hardware_status=cap.status,
                hardware_compatible=not cap.is_blocked,
                downloaded=rec.downloaded,
                cached=rec.cached,
                loadable=rec.loadable,
                runtime_validated=rec.runtime_validated,
                readiness_summary=_derive_readiness_summary(cap, rec),
                recommendation=recommendations.get(prof.id, "Optional"),
                reason=cap.reason,
                license_note=prof.license_note,
            )
        )
    return rows
