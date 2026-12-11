"""Portable offline model-bundle export, verification, and air-gapped import."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from launderlab import __version__
from launderlab.errors import (
    ArchiveSafetyError,
    InsufficientDiskSpaceError,
    SetupError,
)
from launderlab.hardware.capability import evaluate_all_profiles, evaluate_profile_capability
from launderlab.hardware.detector import (
    SystemCapabilities,
    detect_system_capabilities,
    inspect_model_cache_for_profile,
)
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.setup.downloader import (
    collect_required_profile_files,
    verify_required_model_files,
)
from launderlab.setup.setup_state import load_setup_state, save_setup_state
from launderlab.setup.wizard import validate_downloaded_profile
from launderlab.storage.locks import ResourceLock
from launderlab.storage.model_cache import (
    ModelCacheRecord,
    load_model_cache_state,
    refresh_model_cache_records,
    save_model_cache_state,
)
from launderlab.storage.paths import (
    StoragePaths,
    atomic_replace,
    ensure_storage_dirs,
    resolve_storage_paths,
)

BUNDLE_FORMAT_VERSION = 1
MAX_BUNDLE_ARCHIVE_BYTES = 64 * 1024**3
MAX_BUNDLE_EXTRACTED_BYTES = 128 * 1024**3
MAX_BUNDLE_FILES = 10_000
SAFE_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_MODEL_SUFFIXES = {".json", ".safetensors", ".txt", ".model", ".vocab"}
DISALLOWED_BUNDLE_SUFFIXES = {".py", ".sh", ".bat", ".ps1", ".pkl", ".pickle", ".ckpt", ".bin", ".exe", ".so", ".dll"}


@dataclass(frozen=True)
class BundleProfileEntry:
    """Single profile section inside bundle.json."""

    profile_id: str
    model_id: str
    vae_id: str
    revision: str
    mode: str
    component_type: str
    required_files: list[str]
    file_count: int
    total_bytes: int
    source_cache_path: str
    model_sha256: str
    license_url: str
    license_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundleProfileEntry:
        return cls(
            profile_id=str(data["profile_id"]),
            model_id=str(data["model_id"]),
            vae_id=str(data.get("vae_id") or data["model_id"]),
            revision=str(data["revision"]),
            mode=str(data["mode"]),
            component_type=str(data["component_type"]),
            required_files=[str(x) for x in data.get("required_files", [])],
            file_count=int(data["file_count"]),
            total_bytes=int(data["total_bytes"]),
            source_cache_path=str(data.get("source_cache_path", "")),
            model_sha256=str(data["model_sha256"]),
            license_url=str(data.get("license_url", "")),
            license_name=str(data.get("license_name", "")),
        )


@dataclass(frozen=True)
class BundleManifest:
    """Typed representation of bundle.json inside an offline transfer archive."""

    bundle_format_version: int
    created_at: str
    created_by: str
    application_version: str
    profiles: list[BundleProfileEntry]
    archive_sha256: str
    checksums_file: str = "checksums.sha256"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_format_version": self.bundle_format_version,
            "created_at": self.created_at,
            "created_by": self.created_by,
            "application_version": self.application_version,
            "profiles": [p.to_dict() for p in self.profiles],
            "archive_sha256": self.archive_sha256,
            "checksums_file": self.checksums_file,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundleManifest:
        if not isinstance(data, dict):
            raise SetupError("Invalid bundle.json: expected a JSON object.")
        version = data.get("bundle_format_version")
        if version != BUNDLE_FORMAT_VERSION:
            raise SetupError(
                f"Unsupported bundle_format_version {version!r}; expected {BUNDLE_FORMAT_VERSION}."
            )
        raw_profiles = data.get("profiles")
        if not isinstance(raw_profiles, list) or not raw_profiles:
            raise SetupError("Invalid bundle.json: 'profiles' must be a non-empty list.")
        profiles = [BundleProfileEntry.from_dict(item) for item in raw_profiles]
        return cls(
            bundle_format_version=int(version),
            created_at=str(data.get("created_at", "")),
            created_by=str(data.get("created_by", "")),
            application_version=str(data.get("application_version", "")),
            profiles=profiles,
            archive_sha256=str(data.get("archive_sha256", "")),
            checksums_file=str(data.get("checksums_file", "checksums.sha256")),
        )


@dataclass(frozen=True)
class ExportPlanItem:
    """Validated source snapshot details collected prior to archive export."""

    profile: ModelProfile
    snapshot_dir: Path
    revision: str
    required_files: list[tuple[str, Path, int, str]]
    total_bytes: int
    model_sha256: str


@dataclass(frozen=True)
class BundleExportPlan:
    """Preflight plan shown for confirmation before exporting models."""

    destination_path: Path
    archive_format: str
    items: list[ExportPlanItem]
    total_files: int
    total_payload_bytes: int
    available_disk_bytes: int
    source_cache_dir: Path
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination_path": str(self.destination_path),
            "archive_format": self.archive_format,
            "profiles": [item.profile.id for item in self.items],
            "total_files": self.total_files,
            "total_payload_bytes": self.total_payload_bytes,
            "available_disk_bytes": self.available_disk_bytes,
            "source_cache_dir": str(self.source_cache_dir),
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class BundleExportResult:
    """Final export metadata after writing portable archive and checksums."""

    archive_path: str
    archive_format: str
    archive_size_bytes: int
    archive_sha256: str
    sidecar_sha256_path: str
    source_cache_dir: str
    total_files: int
    total_payload_bytes: int
    manifest: BundleManifest
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive_path": self.archive_path,
            "archive_format": self.archive_format,
            "archive_size_bytes": self.archive_size_bytes,
            "archive_sha256": self.archive_sha256,
            "sidecar_sha256_path": self.sidecar_sha256_path,
            "source_cache_dir": self.source_cache_dir,
            "total_files": self.total_files,
            "total_payload_bytes": self.total_payload_bytes,
            "manifest": self.manifest.to_dict(),
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class BundleImportProfileResult:
    """Verification, readiness, and hardware result for one imported profile."""

    profile_id: str
    model_id: str
    revision: str
    files_verified: bool
    downloaded: bool
    cached: bool
    loadable: bool
    runtime_validated: bool
    hardware_status: str
    hardware_compatible: bool
    dry_run_passed: bool
    dry_run_skipped: bool
    peak_vram_gb: float | None
    action_taken: str
    final_status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BundleImportResult:
    """Complete report produced after offline model bundle import."""

    archive_path: str
    archive_size_bytes: int
    archive_sha256: str
    destination_cache_dir: str
    offline_enforced: bool
    file_count: int
    hardware_gpu: str | None
    hardware_vram_gb: float | None
    included_profiles: list[str]
    not_included_profiles: list[str]
    results: list[BundleImportProfileResult]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive_path": self.archive_path,
            "archive_size_bytes": self.archive_size_bytes,
            "archive_sha256": self.archive_sha256,
            "destination_cache_dir": self.destination_cache_dir,
            "offline_enforced": self.offline_enforced,
            "file_count": self.file_count,
            "hardware_gpu": self.hardware_gpu,
            "hardware_vram_gb": self.hardware_vram_gb,
            "included_profiles": self.included_profiles,
            "not_included_profiles": self.not_included_profiles,
            "results": [r.to_dict() for r in self.results],
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class BundleVerifyResult:
    """Structured result for verifying either an archive bundle or the local cache."""

    mode: str
    verified: bool
    archive_path: str | None
    destination_cache_dir: str | None
    archive_sha256: str | None
    file_count: int
    checksum_count: int
    included_profiles: list[str]
    results: list[BundleImportProfileResult]
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "verified": self.verified,
            "archive_path": self.archive_path,
            "destination_cache_dir": self.destination_cache_dir,
            "archive_sha256": self.archive_sha256,
            "file_count": self.file_count,
            "checksum_count": self.checksum_count,
            "included_profiles": self.included_profiles,
            "results": [r.to_dict() for r in self.results],
            "errors": self.errors,
        }


@contextlib.contextmanager
def offline_hf_environment() -> Iterator[None]:
    """Enforce strict offline Hugging Face / Diffusers / Transformers mode."""
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE")
    previous = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k, old in previous.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _has_python_zstandard() -> bool:
    try:
        import zstandard  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:
        return False


def _has_zstd_support() -> bool:
    return _has_python_zstandard() or bool(shutil.which("zstd"))


def _resolve_export_archive_target(output_path: Path) -> tuple[Path, str, list[str]]:
    """Determine final archive path and compression format, using .tar.gz if zstd is missing."""
    warnings: list[str] = []
    name = output_path.name
    lower = name.lower()

    if lower.endswith(".tar.gz") or lower.endswith(".tgz"):
        return output_path, "tar.gz", warnings

    if lower.endswith(".tar.zst") or lower.endswith(".zst"):
        if _has_zstd_support():
            return output_path, "tar.zst", warnings
        stem = name[:-8] if lower.endswith(".tar.zst") else name[:-4]
        fallback = output_path.with_name(f"{stem}.tar.gz")
        warnings.append(
            f"zstd compression is unavailable; falling back to portable stdlib archive '{fallback.name}'."
        )
        return fallback, "tar.gz", warnings

    if _has_zstd_support():
        return output_path.with_name(f"{name}.tar.zst"), "tar.zst", warnings
    fallback = output_path.with_name(f"{name}.tar.gz")
    warnings.append(
        f"zstd compression is unavailable; using portable stdlib archive '{fallback.name}'."
    )
    return fallback, "tar.gz", warnings


def _detect_archive_format(archive_path: Path) -> str:
    lower = archive_path.name.lower()
    if lower.endswith(".tar.zst") or lower.endswith(".zst"):
        return "tar.zst"
    if lower.endswith(".tar.gz") or lower.endswith(".tgz"):
        return "tar.gz"
    if lower.endswith(".tar"):
        return "tar"
    # Inspect magic bytes cleanly when filename has custom extension.
    with archive_path.open("rb") as handle:
        head = handle.read(4)
    if head == b"\x28\xb5\x2f\xfd":
        return "tar.zst"
    if head[:2] == b"\x1f\x8b":
        return "tar.gz"
    return "tar"


def _compute_model_fingerprint(entries: list[tuple[str, Path, int, str]]) -> str:
    payload = "\n".join(f"{sha}  {rel}" for rel, _path, _size, sha in sorted(entries))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_bundle_member_path(raw_name: str) -> str:
    if not raw_name or "\x00" in raw_name:
        raise ArchiveSafetyError(f"Unsafe archive entry path: {raw_name!r}")
    if "\\" in raw_name or re.match(r"^[a-zA-Z]:", raw_name):
        raise ArchiveSafetyError(f"Unsafe non-POSIX archive path: {raw_name!r}")
    if raw_name.startswith("/"):
        raise ArchiveSafetyError(f"Absolute paths are forbidden in offline bundles: {raw_name!r}")

    posix = PurePosixPath(raw_name)
    parts = [p for p in posix.parts if p != "."]
    if not parts:
        return ""
    if ".." in parts:
        raise ArchiveSafetyError(f"Path traversal ('..') forbidden in archive: {raw_name!r}")
    return "/".join(parts)


def _strip_optional_wrapper(names: list[str]) -> str | None:
    if not names:
        return None
    top_levels = {PurePosixPath(n).parts[0] for n in names if n}
    if len(top_levels) == 1:
        top = next(iter(top_levels))
        if top not in {"bundle.json", "checksums.sha256", "README.txt", "models"}:
            return f"{top}/"
    return None


def _validate_bundle_relpath(rel_path: str, *, allow_pickle_weights: bool = False) -> None:
    if rel_path in {"bundle.json", "checksums.sha256", "README.txt"}:
        return
    parts = PurePosixPath(rel_path).parts
    if len(parts) < 3 or parts[0] != "models":
        raise ArchiveSafetyError(
            f"Unexpected entry outside allowed bundle layout: '{rel_path}'."
        )
    filename = parts[-1]
    suffix = Path(filename).suffix.lower()
    if suffix == ".bin" and allow_pickle_weights:
        return
    if suffix in DISALLOWED_BUNDLE_SUFFIXES:
        if suffix == ".bin":
            raise ArchiveSafetyError(
                f"Pickle weight file '.bin' rejected in offline bundle by default (code-execution risk): "
                f"'{rel_path}'. Use .safetensors weights or pass --allow-pickle-weights explicitly."
            )
        raise ArchiveSafetyError(
            f"Disallowed file type '{suffix}' rejected in model bundle: '{rel_path}'."
        )
    if suffix not in ALLOWED_MODEL_SUFFIXES:
        raise ArchiveSafetyError(
            f"Unsupported file extension '{suffix}' rejected in model bundle: '{rel_path}'."
        )


def _parse_checksums_file(text: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if not match:
            raise ArchiveSafetyError(f"Malformed checksum line {line_no} in checksums.sha256.")
        digest = match.group(1).lower()
        rel = _normalize_bundle_member_path(match.group(2).strip())
        if rel in mapping:
            raise ArchiveSafetyError(f"Duplicate checksum entry for '{rel}'.")
        mapping[rel] = digest
    return mapping


def _build_bundle_readme(manifest: BundleManifest) -> str:
    lines = [
        "LaunderLab Offline Model Bundle",
        "================================",
        f"Bundle Format Version: {manifest.bundle_format_version}",
        f"Created At (UTC):      {manifest.created_at}",
        f"Application Version:   {manifest.application_version}",
        f"Payload Digest:        {manifest.archive_sha256}",
        "",
        "Included Model Profiles:",
    ]
    for p in manifest.profiles:
        mb = p.total_bytes / (1024**2)
        lines.append(
            f"  - {p.profile_id}: model_id={p.model_id}, revision={p.revision}, "
            f"files={p.file_count}, size={mb:.1f} MB ({p.mode})"
        )
    lines.extend(
        [
            "",
            "How to Import Offline on Another Computer:",
            "  1. Copy this archive (and optional .sha256 file) via USB / external drive.",
            "  2. IMPORTANT: Copying model files does NOT install Python, PyTorch, CUDA drivers,",
            "     or system packages. Create the target machine's own .venv (via ./start.sh or",
            "     docs/installation.md) and NEVER copy .venv, user datasets, or jobs folders.",
            "  3. Run:",
            "       python -m launderlab models import --input <bundle_path> --offline",
            "     or open LaunderLab UI -> Settings -> Models -> Offline model transfer.",
            "",
            "Note: Target hardware checks and dry-runs run automatically after import.",
            "A model exported from an 8 GB GPU may be marked Blocked on a lower-VRAM GPU.",
            "",
        ]
    )
    return "\n".join(lines)


def plan_model_export(
    profile_ids: list[str],
    output_path: str | Path,
    *,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    require_validated: bool = True,
    allow_pickle_weights: bool = False,
    registry: ModelRegistry | None = None,
    system: SystemCapabilities | None = None,
) -> BundleExportPlan:
    """Validate selected profiles for offline export and compute exact file plan."""
    reg = registry or load_model_registry()
    if not profile_ids:
        raise SetupError("Select at least one model profile to export.")

    ordered_ids: list[str] = []
    for pid in profile_ids:
        clean_id = pid.strip()
        if not clean_id:
            continue
        reg.get(clean_id)
        if clean_id not in ordered_ids:
            ordered_ids.append(clean_id)

    if not ordered_ids:
        raise SetupError("Select at least one valid model profile to export.")

    paths = resolve_storage_paths(data_root=data_root, model_cache_dir=model_cache_dir)
    ensure_storage_dirs(paths)
    sys_info = system or detect_system_capabilities(
        workspace_dir=paths.jobs_dir,
        registry=reg,
        hub_cache_dir=paths.model_cache_dir,
    )
    records = refresh_model_cache_records(
        state_path=paths.model_state_path,
        model_cache_dir=paths.model_cache_dir,
        system=sys_info,
        registry=reg,
        allow_pickle_weights=allow_pickle_weights,
        persist=False,
    )

    items: list[ExportPlanItem] = []
    total_bytes = 0
    total_files = 0
    for pid in ordered_ids:
        prof = reg.get(pid)
        rec = records.get(pid)
        entry = inspect_model_cache_for_profile(
            prof,
            hub_cache_dir=paths.model_cache_dir,
            allow_pickle_weights=allow_pickle_weights,
        )
        if not entry.cached or not entry.snapshot_path:
            raise SetupError(
                f"Cannot export '{pid}': model files are incomplete or not downloaded in {paths.model_cache_dir}."
            )
        snap_dir = Path(entry.snapshot_path)
        ok, missing = verify_required_model_files(
            prof, snap_dir, allow_pickle_weights=allow_pickle_weights
        )
        if not ok:
            raise SetupError(
                f"Cannot export '{pid}': required safetensors/config files are missing ({', '.join(missing[:4])})."
            )
        if require_validated and (rec is None or not rec.runtime_validated):
            raise SetupError(
                f"Cannot export '{pid}': profile must be downloaded AND runtime-validated before export. "
                "Validate models first in Settings or via 'python -m launderlab setup' / 'python -m launderlab models verify'."
            )

        req_paths = collect_required_profile_files(
            prof, snap_dir, allow_pickle_weights=allow_pickle_weights
        )
        if not req_paths:
            raise SetupError(f"Cannot export '{pid}': no required files found under {snap_dir}.")

        file_entries: list[tuple[str, Path, int, str]] = []
        prof_bytes = 0
        for fpath in req_paths:
            resolved = fpath.resolve()
            if not resolved.is_file():
                raise SetupError(
                    f"Cannot export '{pid}': broken symlink or missing target for '{fpath.relative_to(snap_dir)}'."
                )
            rel = fpath.relative_to(snap_dir).as_posix()
            fsize = resolved.stat().st_size
            fsha = _sha256_file(resolved)
            file_entries.append((rel, resolved, fsize, fsha))
            prof_bytes += fsize

        items.append(
            ExportPlanItem(
                profile=prof,
                snapshot_dir=snap_dir,
                revision=snap_dir.name,
                required_files=file_entries,
                total_bytes=prof_bytes,
                model_sha256=_compute_model_fingerprint(file_entries),
            )
        )
        total_bytes += prof_bytes
        total_files += len(file_entries)

    out_resolved, fmt, warnings = _resolve_export_archive_target(Path(output_path).expanduser())
    parent_existing = out_resolved.parent
    while not parent_existing.exists() and parent_existing != parent_existing.parent:
        parent_existing = parent_existing.parent
    free_bytes = shutil.disk_usage(parent_existing).free

    return BundleExportPlan(
        destination_path=out_resolved,
        archive_format=fmt,
        items=items,
        total_files=total_files,
        total_payload_bytes=total_bytes,
        available_disk_bytes=free_bytes,
        source_cache_dir=paths.model_cache_dir,
        warnings=warnings,
    )


def _write_archive_atomically(
    plan: BundleExportPlan,
    manifest: BundleManifest,
    checksums_bytes: bytes,
    readme_bytes: bytes,
    manifest_bytes: bytes,
) -> Path:
    dest = plan.destination_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")

    def _populate_tar(tf: tarfile.TarFile) -> None:
        meta_entries = [
            ("bundle.json", manifest_bytes),
            ("checksums.sha256", checksums_bytes),
            ("README.txt", readme_bytes),
        ]
        for name, data in meta_entries:
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            ti.mode = 0o644
            ti.type = tarfile.REGTYPE
            tf.addfile(ti, io.BytesIO(data))

        for item in plan.items:
            for rel, resolved_path, fsize, _fsha in item.required_files:
                arcname = f"models/{item.profile.id}/{rel}"
                ti = tarfile.TarInfo(name=arcname)
                ti.size = fsize
                ti.mode = 0o644
                ti.type = tarfile.REGTYPE
                with resolved_path.open("rb") as handle:
                    tf.addfile(ti, handle)

    try:
        if plan.archive_format == "tar.gz":
            with tarfile.open(tmp_path, mode="w:gz", compresslevel=3) as tf:
                _populate_tar(tf)
        elif plan.archive_format == "tar.zst":
            if _has_python_zstandard():
                import zstandard  # type: ignore[import-not-found]

                cctx = zstandard.ZstdCompressor(level=3)
                with tmp_path.open("wb") as raw_out, cctx.stream_writer(raw_out) as zout, tarfile.open(
                    fileobj=zout, mode="w|"
                ) as tf:
                    _populate_tar(tf)
            else:
                zstd_bin = shutil.which("zstd")
                if not zstd_bin:
                    raise SetupError("zstd executable was not found for .tar.zst archive creation.")
                with tmp_path.open("wb") as raw_out:
                    proc = subprocess.Popen(
                        [zstd_bin, "-3", "-T0", "-q", "-c"],
                        stdin=subprocess.PIPE,
                        stdout=raw_out,
                        stderr=subprocess.PIPE,
                    )
                    assert proc.stdin is not None
                    try:
                        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
                            _populate_tar(tf)
                    finally:
                        proc.stdin.close()
                    stderr_bytes = proc.stderr.read() if proc.stderr else b""
                    if proc.stderr is not None:
                        proc.stderr.close()
                    proc.wait()
                    if proc.returncode != 0:
                        raise SetupError(
                            f"zstd compression failed ({proc.returncode}): {stderr_bytes.decode(errors='replace')}"
                        )
        else:
            with tarfile.open(tmp_path, mode="w") as tf:
                _populate_tar(tf)

        atomic_replace(tmp_path, dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def export_model_bundle(
    profile_ids: list[str],
    output_path: str | Path,
    *,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    require_validated: bool = True,
    allow_pickle_weights: bool = False,
    auto_confirm: bool = False,
    confirm_callback: Callable[[BundleExportPlan], bool] | None = None,
    registry: ModelRegistry | None = None,
    system: SystemCapabilities | None = None,
) -> BundleExportResult:
    """Create a portable offline model bundle archive with bundle.json and checksums.sha256."""
    plan = plan_model_export(
        profile_ids,
        output_path,
        data_root=data_root,
        model_cache_dir=model_cache_dir,
        require_validated=require_validated,
        allow_pickle_weights=allow_pickle_weights,
        registry=registry,
        system=system,
    )

    needed_bytes = int(plan.total_payload_bytes * 1.05) + 10 * 1024 * 1024
    if plan.available_disk_bytes < needed_bytes:
        raise InsufficientDiskSpaceError(
            f"Exporting requires approximately {needed_bytes / (1024**3):.2f} GB of free disk space "
            f"at {plan.destination_path.parent}, but only {plan.available_disk_bytes / (1024**3):.2f} GB is available."
        )

    if not auto_confirm and (confirm_callback is None or not confirm_callback(plan)):
        raise SetupError(
            "Model bundle export was cancelled before writing archive (pass --yes to skip confirmation)."
        )

    manifest_entries: list[BundleProfileEntry] = []
    checksum_lines: list[str] = []
    for item in plan.items:
        rel_paths = [rel for rel, _p, _sz, _sha in item.required_files]
        manifest_entries.append(
            BundleProfileEntry(
                profile_id=item.profile.id,
                model_id=item.profile.model_id,
                vae_id=item.profile.vae_id,
                revision=item.revision,
                mode=item.profile.mode,
                component_type="vae" if item.profile.component == "vae" else "pipeline",
                required_files=rel_paths,
                file_count=len(item.required_files),
                total_bytes=item.total_bytes,
                source_cache_path=str(item.snapshot_dir),
                model_sha256=item.model_sha256,
                license_url=item.profile.license_url,
                license_name=item.profile.license_note,
            )
        )
        for rel, _p, _sz, fsha in item.required_files:
            checksum_lines.append(f"{fsha}  models/{item.profile.id}/{rel}")

    created_at = datetime.now(UTC).isoformat()
    provisional_manifest = BundleManifest(
        bundle_format_version=BUNDLE_FORMAT_VERSION,
        created_at=created_at,
        created_by="LaunderLab",
        application_version=__version__,
        profiles=manifest_entries,
        archive_sha256="",
        checksums_file="checksums.sha256",
    )
    readme_bytes = _build_bundle_readme(provisional_manifest).encode("utf-8")
    readme_sha = _sha256_bytes(readme_bytes)

    all_payload_lines = sorted([*checksum_lines, f"{readme_sha}  README.txt"])
    payload_digest = _sha256_bytes("\n".join(all_payload_lines).encode("utf-8"))

    final_manifest = BundleManifest(
        bundle_format_version=BUNDLE_FORMAT_VERSION,
        created_at=created_at,
        created_by="LaunderLab",
        application_version=__version__,
        profiles=manifest_entries,
        archive_sha256=payload_digest,
        checksums_file="checksums.sha256",
    )
    manifest_bytes = json.dumps(final_manifest.to_dict(), indent=2).encode("utf-8")
    manifest_sha = _sha256_bytes(manifest_bytes)
    readme_bytes = _build_bundle_readme(final_manifest).encode("utf-8")
    readme_sha = _sha256_bytes(readme_bytes)

    final_checksum_lines = sorted(
        [*checksum_lines, f"{readme_sha}  README.txt", f"{manifest_sha}  bundle.json"]
    )
    checksums_bytes = ("\n".join(final_checksum_lines) + "\n").encode("utf-8")

    paths = resolve_storage_paths(data_root=data_root, model_cache_dir=model_cache_dir)
    with ResourceLock(paths.models_dir / ".download.lock", resource="offline_bundle_export"):
        written_path = _write_archive_atomically(
            plan,
            final_manifest,
            checksums_bytes,
            readme_bytes,
            manifest_bytes,
        )

    final_sha256 = _sha256_file(written_path)
    sidecar_path = written_path.with_name(f"{written_path.name}.sha256")
    sidecar_tmp = sidecar_path.with_name(f".{sidecar_path.name}.tmp")
    sidecar_tmp.write_text(f"{final_sha256}  {written_path.name}\n", encoding="utf-8")
    atomic_replace(sidecar_tmp, sidecar_path)

    return BundleExportResult(
        archive_path=str(written_path),
        archive_format=plan.archive_format,
        archive_size_bytes=written_path.stat().st_size,
        archive_sha256=final_sha256,
        sidecar_sha256_path=str(sidecar_path),
        source_cache_dir=str(plan.source_cache_dir),
        total_files=plan.total_files,
        total_payload_bytes=plan.total_payload_bytes,
        manifest=final_manifest,
        warnings=plan.warnings,
    )


@contextlib.contextmanager
def _open_archive_tar_stream(archive_path: Path, fmt: str) -> Iterator[tarfile.TarFile]:
    if fmt == "tar.gz":
        with tarfile.open(archive_path, mode="r:gz") as tf:
            yield tf
        return
    if fmt == "tar":
        with tarfile.open(archive_path, mode="r:") as tf:
            yield tf
        return
    if fmt == "tar.zst":
        if _has_python_zstandard():
            import zstandard  # type: ignore[import-not-found]

            dctx = zstandard.ZstdDecompressor()
            with archive_path.open("rb") as raw_in, dctx.stream_reader(raw_in) as zin, tarfile.open(
                fileobj=zin, mode="r|"
            ) as tf:
                yield tf
            return
        zstd_bin = shutil.which("zstd")
        if not zstd_bin:
            raise SetupError(
                "Cannot read .tar.zst archive: neither Python 'zstandard' nor system 'zstd' was found. "
                "Install zstd or export/import a .tar.gz bundle."
            )
        proc = subprocess.Popen(
            [zstd_bin, "-d", "-q", "-c", str(archive_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        err = b""
        stream_failed = False
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                yield tf
        except Exception:
            stream_failed = True
            raise
        finally:
            proc.stdout.close()
            if stream_failed and proc.poll() is None:
                proc.terminate()
            err = proc.stderr.read() if proc.stderr else b""
            if proc.stderr is not None:
                proc.stderr.close()
            proc.wait()
        if proc.returncode != 0 and not stream_failed:
            raise ArchiveSafetyError(
                f"Corrupted .tar.zst archive ({proc.returncode}): {err.decode(errors='replace').strip()}"
            )
        return
    raise ArchiveSafetyError(f"Unsupported archive format '{fmt}'.")


def _extract_and_verify_bundle(
    archive_path: Path,
    staging_dir: Path,
    *,
    max_archive_bytes: int = MAX_BUNDLE_ARCHIVE_BYTES,
    max_extracted_bytes: int = MAX_BUNDLE_EXTRACTED_BYTES,
    allow_pickle_weights: bool = False,
    registry: ModelRegistry | None = None,
) -> tuple[BundleManifest, dict[str, str], str]:
    """Safely unpack untrusted offline bundle to staging_dir and verify every checksum."""
    reg = registry or load_model_registry()
    if not archive_path.is_file():
        raise ArchiveSafetyError(f"Bundle archive not found: {archive_path}")

    archive_size = archive_path.stat().st_size
    if archive_size <= 0:
        raise ArchiveSafetyError(f"Bundle archive is empty: {archive_path}")
    if archive_size > max_archive_bytes:
        raise ArchiveSafetyError(
            f"Bundle archive exceeds maximum allowed size ({archive_size} > {max_archive_bytes} bytes)."
        )

    actual_archive_sha = _sha256_file(archive_path)
    sidecar = archive_path.with_name(f"{archive_path.name}.sha256")
    if sidecar.is_file():
        sidecar_map = _parse_checksums_file(sidecar.read_text(encoding="utf-8"))
        expected = sidecar_map.get(archive_path.name) or (
            next(iter(sidecar_map.values())) if len(sidecar_map) == 1 else None
        )
        if expected and expected != actual_archive_sha:
            raise ArchiveSafetyError(
                f"Archive checksum mismatch against {sidecar.name}: expected {expected}, got {actual_archive_sha}."
            )

    fmt = _detect_archive_format(archive_path)
    raw_records: list[tuple[str, bytes | None, int]] = []
    # First pass extracts into temporary unstripped dir while validating tar safety strictly.
    raw_dir = staging_dir / "_raw_extract"
    raw_dir.mkdir(parents=True, exist_ok=True)

    seen_raw_paths: set[str] = set()
    extracted_total = 0
    file_count = 0
    extracted_shas_raw: dict[str, str] = {}

    try:
        with _open_archive_tar_stream(archive_path, fmt) as tf:
            for member in tf:
                norm_name = _normalize_bundle_member_path(member.name)
                if not norm_name:
                    continue
                if member.issym() or member.islnk():
                    raise ArchiveSafetyError(
                        f"Symlink/hardlink entries are forbidden in model bundles: '{member.name}'."
                    )
                if not (member.isreg() or member.isdir()):
                    raise ArchiveSafetyError(
                        f"Special device/pipe entry forbidden in model bundles: '{member.name}'."
                    )
                if member.isdir():
                    continue

                if norm_name in seen_raw_paths:
                    raise ArchiveSafetyError(f"Duplicate archive entry path: '{norm_name}'.")
                seen_raw_paths.add(norm_name)

                file_count += 1
                if file_count > MAX_BUNDLE_FILES:
                    raise ArchiveSafetyError(
                        f"Bundle exceeds maximum file limit ({MAX_BUNDLE_FILES})."
                    )
                if member.size < 0:
                    raise ArchiveSafetyError(f"Invalid negative file size for '{norm_name}'.")
                if extracted_total + member.size > max_extracted_bytes:
                    raise InsufficientDiskSpaceError(
                        f"Extracted bundle size exceeds limit ({max_extracted_bytes} bytes)."
                    )

                raw_resolved = raw_dir.resolve()
                out_file = (raw_resolved / norm_name).resolve()
                if os.path.commonpath([str(raw_resolved), str(out_file)]) != str(raw_resolved):
                    raise ArchiveSafetyError(f"Extracted path escaped staging dir: '{norm_name}'.")
                out_file.parent.mkdir(parents=True, exist_ok=True)

                src_f = tf.extractfile(member)
                if src_f is None:
                    raise ArchiveSafetyError(f"Unable to read archive payload for '{norm_name}'.")
                digest = hashlib.sha256()
                bytes_written = 0
                with out_file.open("wb") as dst_f:
                    while chunk := src_f.read(1024 * 1024):
                        bytes_written += len(chunk)
                        extracted_total += len(chunk)
                        if extracted_total > max_extracted_bytes:
                            raise InsufficientDiskSpaceError(
                                f"Extracted bundle size exceeds limit ({max_extracted_bytes} bytes)."
                            )
                        digest.update(chunk)
                        dst_f.write(chunk)
                if bytes_written != member.size:
                    raise ArchiveSafetyError(
                        f"Truncated payload for '{norm_name}': expected {member.size}, read {bytes_written}."
                    )
                extracted_shas_raw[norm_name] = digest.hexdigest()
                raw_records.append((norm_name, None, bytes_written))
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ArchiveSafetyError(f"Failed reading model bundle archive '{archive_path}': {exc}") from exc

    # Normalize optional top-level wrapper folder once, enforcing layout rules on every entry.
    wrapper = _strip_optional_wrapper(list(extracted_shas_raw.keys()))
    payload_dir = staging_dir / "payload"
    payload_dir.mkdir(parents=True, exist_ok=True)
    extracted_shas: dict[str, str] = {}

    for raw_rel, sha in extracted_shas_raw.items():
        clean_rel = raw_rel[len(wrapper) :] if wrapper and raw_rel.startswith(wrapper) else raw_rel
        _validate_bundle_relpath(clean_rel, allow_pickle_weights=allow_pickle_weights)
        if clean_rel in extracted_shas:
            raise ArchiveSafetyError(f"Conflicting normalized path '{clean_rel}' in bundle.")
        extracted_shas[clean_rel] = sha
        payload_resolved = payload_dir.resolve()
        dest_file = (payload_resolved / clean_rel).resolve()
        if os.path.commonpath([str(payload_resolved), str(dest_file)]) != str(payload_resolved):
            raise ArchiveSafetyError(f"Normalized path escaped staging dir: '{clean_rel}'.")
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(raw_dir / raw_rel, dest_file)

    shutil.rmtree(raw_dir, ignore_errors=True)

    manifest_file = payload_dir / "bundle.json"
    checksums_file = payload_dir / "checksums.sha256"
    if not manifest_file.is_file():
        raise ArchiveSafetyError("Invalid bundle: missing bundle.json.")
    if not checksums_file.is_file():
        raise ArchiveSafetyError("Invalid bundle: missing checksums.sha256.")

    try:
        manifest = BundleManifest.from_dict(json.loads(manifest_file.read_text(encoding="utf-8")))
    except SetupError:
        raise
    except Exception as exc:
        raise ArchiveSafetyError(f"Malformed bundle.json: {exc}") from exc

    recorded_checksums = _parse_checksums_file(checksums_file.read_text(encoding="utf-8"))
    for rel_path, actual_sha in extracted_shas.items():
        if rel_path == "checksums.sha256":
            continue
        expected_sha = recorded_checksums.get(rel_path)
        if expected_sha is None:
            raise ArchiveSafetyError(
                f"File '{rel_path}' is present in the bundle without a checksums.sha256 entry."
            )
        if expected_sha != actual_sha:
            raise ArchiveSafetyError(
                f"Checksum mismatch for '{rel_path}': expected {expected_sha}, got {actual_sha}."
            )

    for rel_path in recorded_checksums:
        if rel_path not in extracted_shas:
            raise ArchiveSafetyError(
                f"File '{rel_path}' listed in checksums.sha256 is missing from the archive."
            )

    # Validate each profile manifest entry, file completeness, and profile fingerprint.
    seen_profiles: set[str] = set()
    for p_entry in manifest.profiles:
        if p_entry.profile_id in seen_profiles:
            raise ArchiveSafetyError(
                f"Duplicate profile '{p_entry.profile_id}' inside bundle.json."
            )
        seen_profiles.add(p_entry.profile_id)
        prof = reg.get(p_entry.profile_id)
        if p_entry.model_id != prof.model_id:
            raise ArchiveSafetyError(
                f"Profile '{prof.id}' model_id mismatch: bundle has '{p_entry.model_id}', "
                f"registry expects '{prof.model_id}'."
            )
        prof_stage_dir = payload_dir / "models" / prof.id
        if not prof_stage_dir.is_dir():
            raise ArchiveSafetyError(
                f"Profile '{prof.id}' listed in bundle.json is missing directory models/{prof.id}/."
            )
        ok, missing = verify_required_model_files(
            prof, prof_stage_dir, allow_pickle_weights=allow_pickle_weights
        )
        if not ok:
            raise ArchiveSafetyError(
                f"Profile '{prof.id}' in bundle is incomplete (missing: {', '.join(missing[:4])})."
            )
        file_tuples: list[tuple[str, Path, int, str]] = []
        prefix = f"models/{prof.id}/"
        for rel_path, sha in extracted_shas.items():
            if rel_path.startswith(prefix):
                sub_rel = rel_path[len(prefix) :]
                file_tuples.append(
                    (sub_rel, payload_dir / rel_path, (payload_dir / rel_path).stat().st_size, sha)
                )
        computed_model_sha = _compute_model_fingerprint(file_tuples)
        if p_entry.model_sha256 and computed_model_sha != p_entry.model_sha256:
            raise ArchiveSafetyError(
                f"Model fingerprint mismatch for '{prof.id}': expected {p_entry.model_sha256}, "
                f"got {computed_model_sha}."
            )

    return manifest, extracted_shas, actual_archive_sha


def _atomic_install_snapshot(
    *,
    profile: ModelProfile,
    source_snapshot_dir: Path,
    revision: str,
    model_cache_dir: Path,
    action: str,
    existing_snapshot_dir: Path | None,
    move_source: bool = False,
) -> Path:
    """Install verified model snapshot atomically into Hugging Face Hub cache structure."""
    repo_id = profile.vae_id if profile.mode == "vae_encode_decode" else profile.model_id
    repo_dir = model_cache_dir / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    refs_dir = repo_dir / "refs"
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    target_snapshot = snapshots_dir / revision
    tmp_stage = snapshots_dir / f".importing_{revision}_{uuid.uuid4().hex[:8]}"
    try:
        if move_source:
            try:
                os.replace(source_snapshot_dir, tmp_stage)
            except OSError:
                shutil.move(str(source_snapshot_dir), str(tmp_stage))
        else:
            shutil.copytree(source_snapshot_dir, tmp_stage)
        if action == "replace":
            if (
                profile.mode == "vae_encode_decode"
                and profile.vae_subfolder
                and target_snapshot.is_dir()
                and (target_snapshot / "model_index.json").is_file()
            ):
                # Preserve sibling pipeline components (unet/, text_encoder/) sharing the same snapshot.
                sub = profile.vae_subfolder.strip("/")
                src_sub = tmp_stage / sub
                dst_sub = target_snapshot / sub
                backup_sub: Path | None = None
                if src_sub.is_dir():
                    if dst_sub.is_dir():
                        backup_sub = target_snapshot / f".backup_{sub}_{uuid.uuid4().hex[:8]}"
                        atomic_replace(dst_sub, backup_sub)
                    try:
                        atomic_replace(src_sub, dst_sub)
                    except Exception:
                        if backup_sub is not None and backup_sub.is_dir() and not dst_sub.exists():
                            atomic_replace(backup_sub, dst_sub)
                        raise
                    if backup_sub is not None and backup_sub.is_dir():
                        shutil.rmtree(backup_sub, ignore_errors=True)
                shutil.rmtree(tmp_stage, ignore_errors=True)
            else:
                backup_target: Path | None = None
                if target_snapshot.is_dir():
                    backup_target = snapshots_dir / f".backup_{revision}_{uuid.uuid4().hex[:8]}"
                    atomic_replace(target_snapshot, backup_target)
                try:
                    atomic_replace(tmp_stage, target_snapshot)
                except Exception:
                    if backup_target is not None and backup_target.is_dir() and not target_snapshot.exists():
                        atomic_replace(backup_target, target_snapshot)
                    raise
                if backup_target is not None and backup_target.is_dir():
                    shutil.rmtree(backup_target, ignore_errors=True)
                if (
                    existing_snapshot_dir is not None
                    and existing_snapshot_dir != target_snapshot
                    and existing_snapshot_dir.is_dir()
                ):
                    shutil.rmtree(existing_snapshot_dir, ignore_errors=True)
        elif target_snapshot.exists():
            # Merge missing/updated component files cleanly (e.g., completing sd21_vae -> sd21_img2img).
            for src_file in tmp_stage.rglob("*"):
                if not src_file.is_file():
                    continue
                rel = src_file.relative_to(tmp_stage)
                dest_file = target_snapshot / rel
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                tmp_file = dest_file.with_name(f".{dest_file.name}.tmp")
                shutil.copy2(src_file, tmp_file)
                atomic_replace(tmp_file, dest_file)
            shutil.rmtree(tmp_stage, ignore_errors=True)
        else:
            atomic_replace(tmp_stage, target_snapshot)

        ref_main = refs_dir / "main"
        if action != "alongside" or not ref_main.is_file():
            ref_tmp = refs_dir / f".main.{uuid.uuid4().hex[:8]}.tmp"
            ref_tmp.write_text(revision, encoding="utf-8")
            atomic_replace(ref_tmp, ref_main)
        elif action == "alongside":
            ref_alt = refs_dir / f"imported_{revision[:12]}"
            ref_alt.write_text(revision, encoding="utf-8")

        return target_snapshot
    finally:
        if tmp_stage.exists():
            shutil.rmtree(tmp_stage, ignore_errors=True)


def _evaluate_profile_offline(
    profile: ModelProfile,
    *,
    paths: StoragePaths,
    system: SystemCapabilities,
    registry: ModelRegistry,
    action_taken: str,
    run_dry_run: bool = True,
    allow_pickle_weights: bool = False,
    runner_factory: Callable[[ModelProfile, str, str, bool], Any] | None = None,
) -> BundleImportProfileResult:
    """Verify files, test offline local loading, evaluate target GPU/CPU, and dry-run."""
    cap = evaluate_profile_capability(profile, system)
    entry = inspect_model_cache_for_profile(
        profile,
        hub_cache_dir=paths.model_cache_dir,
        allow_pickle_weights=allow_pickle_weights,
    )
    if not entry.cached or not entry.snapshot_path:
        return BundleImportProfileResult(
            profile_id=profile.id,
            model_id=profile.model_id,
            revision="",
            files_verified=False,
            downloaded=False,
            cached=False,
            loadable=False,
            runtime_validated=False,
            hardware_status=cap.status,
            hardware_compatible=not cap.is_blocked,
            dry_run_passed=False,
            dry_run_skipped=True,
            peak_vram_gb=None,
            action_taken=action_taken,
            final_status="Failed",
            reason="Cached model files missing after offline check.",
        )

    snap_dir = Path(entry.snapshot_path)
    rev = snap_dir.name
    files_ok, missing = verify_required_model_files(
        profile, snap_dir, allow_pickle_weights=allow_pickle_weights
    )
    if not files_ok:
        return BundleImportProfileResult(
            profile_id=profile.id,
            model_id=profile.model_id,
            revision=rev,
            files_verified=False,
            downloaded=False,
            cached=False,
            loadable=False,
            runtime_validated=False,
            hardware_status=cap.status,
            hardware_compatible=not cap.is_blocked,
            dry_run_passed=False,
            dry_run_skipped=True,
            peak_vram_gb=None,
            action_taken=action_taken,
            final_status="Failed",
            reason=f"Missing required files: {', '.join(missing[:4])}",
        )

    if cap.is_blocked:
        # Check CPU/local loadability metadata safely only if runner_factory injected; never allocate huge blocked GPU tensors.
        loadable = False
        if runner_factory is not None:
            try:
                runner = runner_factory(profile, "cpu", "float32", False)
                if hasattr(runner, "load"):
                    runner.load()
                if hasattr(runner, "unload"):
                    runner.unload()
                loadable = True
            except Exception:
                loadable = False
        records = load_model_cache_state(paths.model_state_path)
        rec = ModelCacheRecord(
            profile=profile.id,
            model_id=profile.model_id,
            vae_id=profile.vae_id,
            local_path=str(snap_dir),
            revision=rev,
            downloaded=True,
            cached=True,
            loadable=loadable,
            runtime_validated=False,
            disk_usage_bytes=inspect_and_size(snap_dir),
            approx_download_size_gb=profile.approx_download_size_gb,
            notes=f"Blocked on this device: {cap.reason}",
        )
        records[profile.id] = rec
        save_model_cache_state(records, paths.model_state_path)
        return BundleImportProfileResult(
            profile_id=profile.id,
            model_id=profile.model_id,
            revision=rev,
            files_verified=True,
            downloaded=True,
            cached=True,
            loadable=loadable,
            runtime_validated=False,
            hardware_status=cap.status,
            hardware_compatible=False,
            dry_run_passed=False,
            dry_run_skipped=True,
            peak_vram_gb=None,
            action_taken=action_taken,
            final_status="Blocked on this device",
            reason=cap.reason,
        )

    if not run_dry_run:
        loadable = False
        load_err: str | None = None
        runner = None
        try:
            if runner_factory is not None:
                runner = runner_factory(profile, cap.recommended_device, cap.recommended_dtype, False)
            elif profile.mode == "vae_encode_decode":
                from launderlab.models.vae_runner import VaeRunner

                runner = VaeRunner(
                    profile=profile,
                    device=cap.recommended_device,
                    dtype=cap.recommended_dtype,
                    local_files_only=True,
                    cache_dir=paths.model_cache_dir,
                    enable_vae_slicing=cap.use_vae_slicing,
                    allow_pickle_weights=allow_pickle_weights,
                )
            else:
                from launderlab.models.img2img_runner import Img2ImgRunner

                runner = Img2ImgRunner(
                    profile=profile,
                    device=cap.recommended_device,
                    dtype=cap.recommended_dtype,
                    local_files_only=True,
                    cache_dir=paths.model_cache_dir,
                    enable_cpu_offload=cap.use_cpu_offload,
                    enable_vae_slicing=cap.use_vae_slicing,
                    enable_attention_slicing=cap.use_attention_slicing,
                    allow_pickle_weights=allow_pickle_weights,
                )
            if hasattr(runner, "load"):
                runner.load()
            loadable = True
        except Exception as exc:
            load_err = str(exc)
        finally:
            if runner is not None and hasattr(runner, "unload"):
                runner.unload()

        records = load_model_cache_state(paths.model_state_path)
        records[profile.id] = ModelCacheRecord(
            profile=profile.id,
            model_id=profile.model_id,
            vae_id=profile.vae_id,
            local_path=str(snap_dir),
            revision=rev,
            downloaded=True,
            cached=True,
            loadable=loadable,
            runtime_validated=False,
            disk_usage_bytes=inspect_and_size(snap_dir),
            approx_download_size_gb=profile.approx_download_size_gb,
            notes="Loaded offline; dry-run disabled (--no-dry-run)." if loadable else f"Offline load failed: {load_err}",
        )
        save_model_cache_state(records, paths.model_state_path)
        return BundleImportProfileResult(
            profile_id=profile.id,
            model_id=profile.model_id,
            revision=rev,
            files_verified=True,
            downloaded=True,
            cached=True,
            loadable=loadable,
            runtime_validated=False,
            hardware_status=cap.status,
            hardware_compatible=True,
            dry_run_passed=False,
            dry_run_skipped=True,
            peak_vram_gb=None,
            action_taken=action_taken,
            final_status="Loadable (dry-run skipped)" if loadable else "Failed",
            reason="Offline load passed; hardware dry-run skipped." if loadable else (load_err or "Offline load failed."),
        )

    rec = validate_downloaded_profile(
        profile,
        system,
        cap,
        model_cache_dir=paths.model_cache_dir,
        state_path=paths.model_state_path,
        allow_pickle_weights=allow_pickle_weights,
        runner_factory=runner_factory,
    )
    if rec.runtime_validated:
        if cap.status == "available":
            final_status = "Ready"
        elif cap.status == "available_with_restrictions":
            final_status = "Restricted"
        else:
            final_status = "Experimental"
    else:
        final_status = "Failed"

    return BundleImportProfileResult(
        profile_id=profile.id,
        model_id=profile.model_id,
        revision=rev,
        files_verified=True,
        downloaded=rec.downloaded,
        cached=rec.cached,
        loadable=rec.loadable,
        runtime_validated=rec.runtime_validated,
        hardware_status=cap.status,
        hardware_compatible=True,
        dry_run_passed=rec.runtime_validated,
        dry_run_skipped=False,
        peak_vram_gb=rec.validated_peak_vram_gb,
        action_taken=action_taken,
        final_status=final_status,
        reason=cap.reason if rec.runtime_validated else rec.notes,
    )


def inspect_and_size(directory: Path) -> int:
    from launderlab.storage.model_cache import compute_directory_size_bytes

    return compute_directory_size_bytes(directory)


def import_model_bundle(
    archive_path: str | Path,
    *,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    conflict_policy: str = "ask",
    conflict_resolver: Callable[[str, str | None, str], str] | None = None,
    run_dry_run: bool = True,
    allow_pickle_weights: bool = False,
    max_archive_bytes: int = MAX_BUNDLE_ARCHIVE_BYTES,
    max_extracted_bytes: int = MAX_BUNDLE_EXTRACTED_BYTES,
    registry: ModelRegistry | None = None,
    system: SystemCapabilities | None = None,
    runner_factory: Callable[[ModelProfile, str, str, bool], Any] | None = None,
) -> BundleImportResult:
    """Safely verify, extract, install, and offline-validate a portable model bundle."""
    if conflict_policy not in {"ask", "keep", "replace", "alongside", "cancel"}:
        raise SetupError(f"Unsupported conflict policy '{conflict_policy}'.")

    reg = registry or load_model_registry()
    paths = resolve_storage_paths(data_root=data_root, model_cache_dir=model_cache_dir)
    ensure_storage_dirs(paths)
    archive = Path(archive_path).expanduser().resolve()

    staging_root = Path(tempfile.mkdtemp(prefix="launderlab_import_", dir=str(paths.tmp_dir)))
    warnings: list[str] = []

    try:
        with offline_hf_environment():
            if archive.is_file():
                pre_needed = max(1024 * 1024, int(archive.stat().st_size * 1.1))
                free_tmp_bytes = shutil.disk_usage(paths.tmp_dir).free
                if free_tmp_bytes < pre_needed:
                    raise InsufficientDiskSpaceError(
                        f"Staging offline bundle requires at least {pre_needed / (1024**3):.2f} GB "
                        f"free in {paths.tmp_dir}, but only {free_tmp_bytes / (1024**3):.2f} GB is available."
                    )

            manifest, extracted_shas, archive_sha = _extract_and_verify_bundle(
                archive,
                staging_root,
                max_archive_bytes=max_archive_bytes,
                max_extracted_bytes=max_extracted_bytes,
                allow_pickle_weights=allow_pickle_weights,
                registry=reg,
            )

            total_payload_bytes = sum(p.total_bytes for p in manifest.profiles)
            same_fs = os.stat(staging_root).st_dev == os.stat(paths.model_cache_dir).st_dev
            needed_bytes = (
                max(1024 * 1024, int(total_payload_bytes * 0.05))
                if same_fs
                else int(total_payload_bytes * 1.1)
            )
            free_cache_bytes = shutil.disk_usage(paths.model_cache_dir).free
            if free_cache_bytes < needed_bytes:
                raise InsufficientDiskSpaceError(
                    f"Importing bundle requires approximately {needed_bytes / (1024**3):.2f} GB "
                    f"free in {paths.model_cache_dir}, but only {free_cache_bytes / (1024**3):.2f} GB is available."
                )

            payload_dir = staging_root / "payload"
            actions: dict[str, tuple[str, Path | None]] = {}
            for p_entry in manifest.profiles:
                prof = reg.get(p_entry.profile_id)
                existing = inspect_model_cache_for_profile(
                    prof,
                    hub_cache_dir=paths.model_cache_dir,
                    allow_pickle_weights=allow_pickle_weights,
                )
                existing_rev = Path(existing.snapshot_path).name if existing.snapshot_path else None
                existing_snap = Path(existing.snapshot_path) if existing.snapshot_path else None

                if existing.cached and existing_snap is not None:
                    if conflict_policy == "ask":
                        if conflict_resolver is not None:
                            choice = conflict_resolver(prof.id, existing_rev, p_entry.revision)
                        elif existing_rev == p_entry.revision:
                            choice = "keep"
                            warnings.append(
                                f"{prof.id} (revision {existing_rev}) is already installed; keeping and verifying existing files."
                            )
                        else:
                            raise SetupError(
                                f"Profile '{prof.id}' is already installed with a different revision "
                                f"(existing={existing_rev}, bundle={p_entry.revision}). "
                                "Choose Keep, Install alongside, or Replace in Settings, or pass "
                                "--keep-existing / --install-alongside / --replace in CLI."
                            )
                    else:
                        choice = conflict_policy
                    if choice == "cancel":
                        raise SetupError(f"Import cancelled by user due to conflict on '{prof.id}'.")
                    if choice not in {"keep", "replace", "alongside"}:
                        raise SetupError(f"Unsupported conflict resolution '{choice}'.")
                    actions[prof.id] = (choice, existing_snap)
                else:
                    actions[prof.id] = ("install", None)

            with ResourceLock(paths.models_dir / ".download.lock", resource="offline_model_import"):
                for p_entry in manifest.profiles:
                    prof = reg.get(p_entry.profile_id)
                    action, existing_snap = actions[prof.id]
                    if action == "keep":
                        continue
                    _atomic_install_snapshot(
                        profile=prof,
                        source_snapshot_dir=payload_dir / "models" / prof.id,
                        revision=p_entry.revision,
                        model_cache_dir=paths.model_cache_dir,
                        action=action,
                        existing_snapshot_dir=existing_snap,
                        move_source=True,
                    )

            sys_info = system or detect_system_capabilities(
                workspace_dir=paths.jobs_dir,
                registry=reg,
                hub_cache_dir=paths.model_cache_dir,
            )
            refresh_model_cache_records(
                state_path=paths.model_state_path,
                model_cache_dir=paths.model_cache_dir,
                system=sys_info,
                registry=reg,
                allow_pickle_weights=allow_pickle_weights,
            )

            results: list[BundleImportProfileResult] = []
            included_ids = [p.profile_id for p in manifest.profiles]
            for p_entry in manifest.profiles:
                prof = reg.get(p_entry.profile_id)
                action, _ = actions[prof.id]
                action_label = "kept_existing" if action == "keep" else (
                    "installed_alongside" if action == "alongside" else (
                        "replaced" if action == "replace" else "installed"
                    )
                )
                results.append(
                    _evaluate_profile_offline(
                        prof,
                        paths=paths,
                        system=sys_info,
                        registry=reg,
                        action_taken=action_label,
                        run_dry_run=run_dry_run,
                        allow_pickle_weights=allow_pickle_weights,
                        runner_factory=runner_factory,
                    )
                )

            # Update setup_state cleanly if setup exists or initialize offline completion cleanly.
            existing_setup = load_setup_state(paths.setup_json_path)
            all_records = refresh_model_cache_records(
                state_path=paths.model_state_path,
                model_cache_dir=paths.model_cache_dir,
                system=sys_info,
                registry=reg,
                allow_pickle_weights=allow_pickle_weights,
            )
            if existing_setup is None:
                from launderlab.setup.setup_state import SetupState

                now_iso = datetime.now(UTC).isoformat()
                downloaded_all = sorted(pid for pid, r in all_records.items() if r.cached)
                validated_all = sorted(pid for pid, r in all_records.items() if r.runtime_validated)
                save_setup_state(
                    SetupState(
                        setup_version=1,
                        completed=True,
                        completed_at=now_iso,
                        skipped_downloads=False,
                        app_version=__version__,
                        data_root=str(paths.data_root),
                        model_cache_dir=str(paths.model_cache_dir),
                        gpu=sys_info.gpu_name,
                        vram_gb=sys_info.vram_total_gb,
                        cuda_available=sys_info.cuda_available,
                        pytorch_version=sys_info.pytorch_version,
                        selected_profiles=included_ids,
                        downloaded_profiles=downloaded_all,
                        validated_profiles=validated_all,
                        accepted_licenses=[],
                        last_hardware_scan=now_iso,
                    ),
                    paths.setup_json_path,
                )
            else:
                existing_setup.downloaded_profiles = sorted(
                    pid for pid, r in all_records.items() if r.cached
                )
                existing_setup.validated_profiles = sorted(
                    pid for pid, r in all_records.items() if r.runtime_validated
                )
                existing_setup.selected_profiles = sorted(
                    set(existing_setup.selected_profiles) | set(included_ids)
                )
                existing_setup.last_hardware_scan = datetime.now(UTC).isoformat()
                save_setup_state(existing_setup, paths.setup_json_path)

            all_profile_ids = [p.id for p in reg.list_profiles()]
            not_included = [pid for pid in all_profile_ids if pid not in included_ids]
            return BundleImportResult(
                archive_path=str(archive),
                archive_size_bytes=archive.stat().st_size,
                archive_sha256=archive_sha,
                destination_cache_dir=str(paths.model_cache_dir),
                offline_enforced=True,
                file_count=len(extracted_shas),
                hardware_gpu=sys_info.gpu_name,
                hardware_vram_gb=sys_info.vram_total_gb,
                included_profiles=included_ids,
                not_included_profiles=not_included,
                results=results,
                warnings=warnings,
            )
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def verify_model_bundle(
    archive_path: str | Path,
    *,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    allow_pickle_weights: bool = False,
    registry: ModelRegistry | None = None,
    system: SystemCapabilities | None = None,
) -> BundleVerifyResult:
    """Verify an offline bundle archive's manifest, checksums, and required files without modifying cache."""
    reg = registry or load_model_registry()
    paths = resolve_storage_paths(data_root=data_root, model_cache_dir=model_cache_dir)
    ensure_storage_dirs(paths)
    archive = Path(archive_path).expanduser().resolve()
    staging_root = Path(tempfile.mkdtemp(prefix="launderlab_verify_", dir=str(paths.tmp_dir)))

    try:
        with offline_hf_environment():
            manifest, extracted_shas, archive_sha = _extract_and_verify_bundle(
                archive,
                staging_root,
                allow_pickle_weights=allow_pickle_weights,
                registry=reg,
            )
            sys_info = system or detect_system_capabilities(
                workspace_dir=paths.jobs_dir,
                registry=reg,
                hub_cache_dir=paths.model_cache_dir,
            )
            caps = evaluate_all_profiles(sys_info, registry=reg)
            results: list[BundleImportProfileResult] = []
            for p_entry in manifest.profiles:
                cap = caps[p_entry.profile_id]
                results.append(
                    BundleImportProfileResult(
                        profile_id=p_entry.profile_id,
                        model_id=p_entry.model_id,
                        revision=p_entry.revision,
                        files_verified=True,
                        downloaded=True,
                        cached=False,
                        loadable=False,
                        runtime_validated=False,
                        hardware_status=cap.status,
                        hardware_compatible=not cap.is_blocked,
                        dry_run_passed=False,
                        dry_run_skipped=True,
                        peak_vram_gb=None,
                        action_taken="verified_archive_only",
                        final_status="Valid archive (not yet imported)"
                        if not cap.is_blocked
                        else "Valid archive (Blocked on this device)",
                        reason=cap.reason,
                    )
                )
            return BundleVerifyResult(
                mode="archive",
                verified=True,
                archive_path=str(archive),
                destination_cache_dir=None,
                archive_sha256=archive_sha,
                file_count=len(extracted_shas),
                checksum_count=len(extracted_shas) - 1,
                included_profiles=[p.profile_id for p in manifest.profiles],
                results=results,
                errors=[],
            )
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def verify_cached_models(
    *,
    profile_ids: list[str] | None = None,
    data_root: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    run_dry_run: bool = True,
    allow_pickle_weights: bool = False,
    registry: ModelRegistry | None = None,
    system: SystemCapabilities | None = None,
    runner_factory: Callable[[ModelProfile, str, str, bool], Any] | None = None,
) -> BundleVerifyResult:
    """Verify locally cached models completely offline and update readiness metadata."""
    reg = registry or load_model_registry()
    paths = resolve_storage_paths(data_root=data_root, model_cache_dir=model_cache_dir)
    ensure_storage_dirs(paths)
    sys_info = system or detect_system_capabilities(
        workspace_dir=paths.jobs_dir,
        registry=reg,
        hub_cache_dir=paths.model_cache_dir,
    )

    with offline_hf_environment():
        refresh_model_cache_records(
            state_path=paths.model_state_path,
            model_cache_dir=paths.model_cache_dir,
            system=sys_info,
            registry=reg,
            allow_pickle_weights=allow_pickle_weights,
        )
        targets = (
            [reg.get(pid) for pid in profile_ids]
            if profile_ids
            else reg.list_profiles()
        )
        results: list[BundleImportProfileResult] = []
        errors: list[str] = []
        cached_ids: list[str] = []

        for prof in targets:
            entry = inspect_model_cache_for_profile(
                prof,
                hub_cache_dir=paths.model_cache_dir,
                allow_pickle_weights=allow_pickle_weights,
            )
            if not entry.cached:
                cap = evaluate_profile_capability(prof, sys_info)
                results.append(
                    BundleImportProfileResult(
                        profile_id=prof.id,
                        model_id=prof.model_id,
                        revision="",
                        files_verified=False,
                        downloaded=False,
                        cached=False,
                        loadable=False,
                        runtime_validated=False,
                        hardware_status=cap.status,
                        hardware_compatible=not cap.is_blocked,
                        dry_run_passed=False,
                        dry_run_skipped=True,
                        peak_vram_gb=None,
                        action_taken="skipped_not_cached",
                        final_status="Not downloaded",
                        reason=entry.notes,
                    )
                )
                continue
            cached_ids.append(prof.id)
            res = _evaluate_profile_offline(
                prof,
                paths=paths,
                system=sys_info,
                registry=reg,
                action_taken="verified_cache",
                run_dry_run=run_dry_run,
                allow_pickle_weights=allow_pickle_weights,
                runner_factory=runner_factory,
            )
            results.append(res)
            if res.final_status == "Failed":
                errors.append(f"{prof.id}: {res.reason}")

        verified = len(errors) == 0 and (bool(cached_ids) or bool(profile_ids))
        if not cached_ids and not profile_ids:
            verified = True
        return BundleVerifyResult(
            mode="cache",
            verified=verified,
            archive_path=None,
            destination_cache_dir=str(paths.model_cache_dir),
            archive_sha256=None,
            file_count=0,
            checksum_count=0,
            included_profiles=cached_ids,
            results=results,
            errors=errors,
        )
