"""Deterministic parent lineage, seed derivation, and filesystem-safe naming."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def sanitize_token(value: str) -> str:
    """Restrict identifier strings to safe ASCII filename tokens."""
    cleaned = SAFE_TOKEN_RE.sub("_", value).strip("_.")
    return cleaned or "item"


def format_sample_id(index: int) -> str:
    """Format zero-padded deterministic sample identifier (1-indexed)."""
    if index < 1:
        raise ValueError(f"Sample index must be >= 1, got {index}.")
    return f"sample_{index:06d}"


def derive_parent_id(original_sha256: str) -> str:
    """Derive a stable family parent_id from the source image SHA-256 digest.

    Method: ``fam_<first 16 hex chars of SHA256(original_image_bytes)>``.
    Because all variants (s=0, low/medium strengths, multiple models, and
    post-processed derivatives) originate from the same input image bytes,
    they share an identical ``parent_id`` across independent jobs, enabling
    leakage-free family-aware dataset splitting.
    """
    normalized = original_sha256.strip().lower()
    if len(normalized) < 16:
        raise ValueError("original_sha256 must be a full hex SHA-256 digest.")
    return f"fam_{normalized[:16]}"


def derive_sample_seed(
    source: Path | bytes,
    model_profile: str,
    strength: float,
    job_seed: int,
    *,
    seed_policy: str = "derived",
) -> int:
    """Derive a deterministic 31-bit integer seed.

    For ``fixed`` policy, returns ``job_seed`` masked to 31 non-negative bits.
    For ``derived`` policy, computes:
    ``SHA256(original_bytes + model_profile + strength + job_seed)``
    and maps the leading 8 bytes into ``[0, 2**31 - 1]``.
    """
    if seed_policy == "fixed":
        return int(job_seed) & 0x7FFFFFFF
    if seed_policy != "derived":
        raise ValueError(f"Unsupported seed_policy '{seed_policy}'.")

    hasher = hashlib.sha256()
    if isinstance(source, Path):
        with source.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
    else:
        hasher.update(source)

    suffix = f"|{model_profile}|{strength:.6f}|{int(job_seed)}".encode()
    hasher.update(suffix)
    digest = hasher.digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFF


def build_variant_tag(
    *,
    postprocess_enabled: bool = False,
    resize_scale: float | None = None,
    jpeg_quality: int | None = None,
    blur_radius: float | None = None,
    output_format: str | None = None,
) -> str:
    """Create a deterministic, concise variant suffix for output filenames."""
    if not postprocess_enabled:
        return "base"
    parts: list[str] = []
    if resize_scale is not None:
        parts.append(f"scale{resize_scale:.2f}".replace(".", "p"))
    if blur_radius is not None:
        parts.append(f"blur{blur_radius:.1f}".replace(".", "p"))
    if jpeg_quality is not None:
        parts.append(f"jpeg{jpeg_quality}")
    if output_format is not None:
        parts.append(output_format.lower())
    return sanitize_token("_".join(parts) if parts else "pp")


def format_output_filename(
    *,
    sample_id: str,
    profile_id: str,
    strength: float,
    variant: str = "base",
    output_format: str = "png",
) -> str:
    """Format deterministic filesystem-safe output filename."""
    ext = output_format.lower().lstrip(".")
    if ext == "jpeg":
        ext = "jpg"
    return (
        f"{sanitize_token(sample_id)}__{sanitize_token(profile_id)}"
        f"__s{strength:.2f}__{sanitize_token(variant)}.{sanitize_token(ext)}"
    )
