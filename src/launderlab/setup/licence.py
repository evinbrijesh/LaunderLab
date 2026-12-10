"""Model licence disclosures and acceptance validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from launderlab.errors import SetupError
from launderlab.models.registry import ModelProfile


@dataclass(frozen=True)
class LicenseInfo:
    """Licence and access metadata displayed before model downloads."""

    profile_id: str
    model_id: str
    requires_acceptance: bool
    requires_auth: bool
    license_note: str
    license_url: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_license_table(profiles: list[ModelProfile]) -> list[LicenseInfo]:
    """Build structured licence disclosures for all requested profiles."""
    return [
        LicenseInfo(
            profile_id=p.id,
            model_id=p.model_id,
            requires_acceptance=p.requires_license_acceptance,
            requires_auth=p.requires_auth,
            license_note=p.license_note or "Upstream repository licence terms apply.",
            license_url=p.license_url,
        )
        for p in profiles
    ]


def validate_license_acceptance(
    selected_profiles: list[ModelProfile],
    *,
    accepted: bool,
) -> None:
    """Require explicit user acknowledgement when selected models specify licence terms."""
    needs_ack = [p for p in selected_profiles if p.requires_license_acceptance]
    if needs_ack and not accepted:
        names = ", ".join(p.id for p in needs_ack)
        raise SetupError(
            f"Selected model(s) [{names}] require reviewing and accepting upstream model "
            "licence terms before downloading."
        )
