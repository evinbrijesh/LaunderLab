"""Safe ZIP archive inspection and extraction."""

from __future__ import annotations

import os
import posixpath
import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from launderlab.errors import (
    ArchiveSafetyError,
    IncompatibleFilenameError,
    InsufficientDiskSpaceError,
)

CHUNK_SIZE = 1024 * 1024  # 1 MiB
MAX_BOMB_RATIO = 100
_WINDOWS_ILLEGAL_CHARS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


@dataclass(frozen=True)
class ExtractedEntry:
    """Metadata for a single safely extracted file from an input ZIP."""

    logical_relative_path: str
    extracted_path: Path
    compressed_size: int
    uncompressed_size: int


def sanitize_zip_member_path(raw_name: str) -> str:
    """Validate and normalize a ZIP member path, rejecting traversal, absolute, and Windows-unsafe names."""
    if "\x00" in raw_name:
        raise ArchiveSafetyError(f"Rejected NUL byte in ZIP entry: '{raw_name}'.")
    normalized_slashes = raw_name.replace("\\", "/")
    if not normalized_slashes or normalized_slashes.startswith("/"):
        raise ArchiveSafetyError(f"Rejected unsafe absolute path in ZIP: '{raw_name}'.")
    if len(normalized_slashes) >= 2 and normalized_slashes[1] == ":" and normalized_slashes[0].isalpha():
        raise ArchiveSafetyError(f"Rejected drive-qualified path in ZIP: '{raw_name}'.")

    parts = PurePosixPath(normalized_slashes).parts
    if any(part == ".." for part in parts):
        raise ArchiveSafetyError(f"Rejected path traversal ('..') in ZIP entry: '{raw_name}'.")

    cleaned = posixpath.normpath(normalized_slashes).lstrip("./")
    if not cleaned or cleaned == "." or cleaned.startswith("..") or cleaned.startswith("/"):
        raise ArchiveSafetyError(f"Rejected unsafe normalized ZIP path: '{raw_name}'.")

    for segment in PurePosixPath(cleaned).parts:
        if any(ord(ch) < 32 or ch in _WINDOWS_ILLEGAL_CHARS for ch in segment):
            raise IncompatibleFilenameError(
                f"Rejected ZIP entry with control or Windows-illegal characters: '{raw_name}'."
            )
        if segment.endswith(" ") or segment.endswith("."):
            raise IncompatibleFilenameError(
                f"Rejected ZIP entry with trailing space or dot (unsafe on Windows): '{raw_name}'."
            )
        stem = segment.split(".", 1)[0].rstrip(" ").upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise IncompatibleFilenameError(
                f"Rejected ZIP entry with reserved Windows device name '{stem}': '{raw_name}'."
            )
    return cleaned


def _is_symlink_zipinfo(info: zipfile.ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0o170000
    return unix_mode == stat.S_IFLNK


def _is_special_file_zipinfo(info: zipfile.ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == 0:
        return False
    return unix_mode not in (stat.S_IFREG, stat.S_IFDIR)


def _should_ignore_os_junk(rel_path: str) -> bool:
    parts = rel_path.split("/")
    return parts[0] == "__MACOSX" or parts[-1] == ".DS_Store"


def inspect_zip_archive(
    zip_path: Path,
    *,
    max_archive_size_mb: int = 2048,
    max_extracted_size_mb: int = 8192,
    skip_incompatible_entries: bool = False,
    skipped_out: list[str] | None = None,
) -> tuple[list[zipfile.ZipInfo], list[str], int]:
    """Validate ZIP integrity, safety constraints, and duplicate paths without extracting."""
    if not zip_path.is_file():
        raise ArchiveSafetyError(f"Input ZIP file not found: {zip_path}")

    archive_bytes = zip_path.stat().st_size
    max_archive_bytes = max_archive_size_mb * 1024 * 1024
    if archive_bytes > max_archive_bytes:
        raise ArchiveSafetyError(
            f"Input ZIP ({archive_bytes / (1024**2):.1f} MB) exceeds the configured maximum "
            f"archive size limit ({max_archive_size_mb} MB)."
        )

    max_extracted_bytes = max_extracted_size_mb * 1024 * 1024
    entries: list[zipfile.ZipInfo] = []
    seen_paths: dict[str, str] = {}
    duplicate_paths: list[str] = []
    total_uncompressed = 0

    try:
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            for info in zf.infolist():
                if _is_symlink_zipinfo(info):
                    raise ArchiveSafetyError(
                        f"Rejected symlink entry inside ZIP archive: '{info.filename}'."
                    )
                if _is_special_file_zipinfo(info):
                    raise ArchiveSafetyError(
                        f"Rejected non-regular file entry inside ZIP archive: '{info.filename}'."
                    )
                if info.is_dir():
                    # Still verify directory path does not traverse.
                    if info.filename.rstrip("/"):
                        try:
                            sanitize_zip_member_path(info.filename.rstrip("/"))
                        except IncompatibleFilenameError:
                            if not skip_incompatible_entries:
                                raise
                    continue

                try:
                    rel_path = sanitize_zip_member_path(info.filename)
                except IncompatibleFilenameError:
                    if not skip_incompatible_entries:
                        raise
                    if skipped_out is not None:
                        skipped_out.append(info.filename)
                    continue
                if _should_ignore_os_junk(rel_path):
                    continue

                # Check suspicious decompression bomb ratio for large entries.
                if info.file_size > 50 * 1024 * 1024 and info.compress_size > 0:
                    ratio = info.file_size / info.compress_size
                    if ratio > MAX_BOMB_RATIO:
                        raise ArchiveSafetyError(
                            f"Rejected suspected decompression bomb '{rel_path}' "
                            f"(ratio {ratio:.1f}x > {MAX_BOMB_RATIO}x)."
                        )

                total_uncompressed += max(0, info.file_size)
                if total_uncompressed > max_extracted_bytes:
                    raise ArchiveSafetyError(
                        f"Declared extracted dataset size ({total_uncompressed / (1024**2):.1f} MB) "
                        f"exceeds maximum limit ({max_extracted_size_mb} MB)."
                    )

                lower_key = rel_path.lower()
                if lower_key in seen_paths:
                    duplicate_paths.append(rel_path)
                    continue
                seen_paths[lower_key] = rel_path
                entries.append(info)
    except zipfile.BadZipFile as exc:
        raise ArchiveSafetyError(f"Malformed or invalid ZIP archive '{zip_path.name}': {exc}") from exc

    if not entries and not (skip_incompatible_entries and skipped_out):
        raise ArchiveSafetyError(
            f"Input ZIP '{zip_path.name}' contains no extractable files."
        )

    return entries, duplicate_paths, total_uncompressed


def extract_zip_safely(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_archive_size_mb: int = 2048,
    max_extracted_size_mb: int = 8192,
    skip_incompatible_entries: bool = False,
    skipped_out: list[str] | None = None,
) -> tuple[list[ExtractedEntry], list[str], int]:
    """Safely extract a validated ZIP into a job-specific destination directory."""
    entries, duplicate_paths, declared_total = inspect_zip_archive(
        zip_path,
        max_archive_size_mb=max_archive_size_mb,
        max_extracted_size_mb=max_extracted_size_mb,
        skip_incompatible_entries=skip_incompatible_entries,
        skipped_out=skipped_out,
    )

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()

    # Estimate required temporary + output headroom (2.5x declared + 64 MiB buffer).
    required_bytes = int(declared_total * 2.5) + 64 * 1024 * 1024
    free_bytes = shutil.disk_usage(dest_resolved).free
    if free_bytes < required_bytes:
        raise InsufficientDiskSpaceError(
            f"The job needs approximately {required_bytes / (1024**3):.1f} GB of temporary "
            f"disk space, but only {free_bytes / (1024**3):.1f} GB is available."
        )

    max_extracted_bytes = max_extracted_size_mb * 1024 * 1024
    actual_total = 0
    extracted: list[ExtractedEntry] = []

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        for info in entries:
            rel_path = sanitize_zip_member_path(info.filename)
            target_path = (dest_resolved / rel_path).resolve()
            try:
                common_root = os.path.commonpath([str(dest_resolved), str(target_path)])
            except ValueError as exc:
                raise ArchiveSafetyError(
                    f"Resolved extraction path cannot share a root with workspace for '{rel_path}': {exc}"
                ) from exc
            if common_root != str(dest_resolved):
                raise ArchiveSafetyError(
                    f"Resolved extraction path escapes workspace for '{rel_path}'."
                )

            target_path.parent.mkdir(parents=True, exist_ok=True)
            entry_bytes = 0
            try:
                with zf.open(info, mode="r") as src, target_path.open("wb") as dst:
                    while chunk := src.read(CHUNK_SIZE):
                        entry_bytes += len(chunk)
                        actual_total += len(chunk)
                        if actual_total > max_extracted_bytes:
                            raise ArchiveSafetyError(
                                f"Actual extracted size exceeded limit ({max_extracted_size_mb} MB)."
                            )
                        dst.write(chunk)
            except ArchiveSafetyError:
                target_path.unlink(missing_ok=True)
                raise
            except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, ValueError) as exc:
                target_path.unlink(missing_ok=True)
                if skip_incompatible_entries:
                    if skipped_out is not None:
                        skipped_out.append(rel_path)
                    continue
                raise ArchiveSafetyError(
                    f"Failed extracting '{rel_path}' from ZIP: {exc}"
                ) from exc

            extracted.append(
                ExtractedEntry(
                    logical_relative_path=rel_path,
                    extracted_path=target_path,
                    compressed_size=info.compress_size,
                    uncompressed_size=entry_bytes,
                )
            )

    extracted.sort(key=lambda item: item.logical_relative_path)
    return extracted, duplicate_paths, actual_total
