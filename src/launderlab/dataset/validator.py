"""Input dataset preflight validation and resource estimation."""

from __future__ import annotations

import csv
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from launderlab.dataset.archive import extract_zip_safely
from launderlab.dataset.image_io import (
    SUPPORTED_EXTENSIONS,
    compute_sha256_file,
    load_and_normalize_image,
)
from launderlab.dataset.lineage import derive_parent_id, format_sample_id
from launderlab.errors import ImageValidationError
from launderlab.models.registry import ModelProfile
from launderlab.storage.paths import atomic_replace

INPUT_MANIFEST_COLUMNS = [
    "sample_id",
    "parent_id",
    "original_filename",
    "original_relative_path",
    "extracted_path",
    "input_width",
    "input_height",
    "original_mode",
    "input_format",
    "had_alpha",
    "exif_transposed",
    "file_size_bytes",
    "original_sha256",
]


@dataclass
class InputImageRecord:
    """Validated source image record saved in input_manifest.csv."""

    sample_id: str
    parent_id: str
    original_filename: str
    original_relative_path: str
    extracted_path: str
    input_width: int
    input_height: int
    original_mode: str
    input_format: str
    had_alpha: bool
    exif_transposed: bool
    file_size_bytes: int
    original_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetValidationReport:
    """Structured preflight report shown before user confirmation."""

    input_zip: str
    archive_size_bytes: int
    extracted_size_bytes: int
    total_files: int
    supported_count: int
    skipped_count: int
    corrupted_count: int
    duplicate_count: int
    min_width: int | None
    max_width: int | None
    min_height: int | None
    max_height: int | None
    color_mode_counts: dict[str, int] = field(default_factory=dict)
    unsupported_files: list[str] = field(default_factory=list)
    corrupted_images: list[dict[str, str]] = field(default_factory=list)
    duplicate_paths: list[str] = field(default_factory=list)
    estimated_output_bytes: int = 0
    required_temp_bytes: int = 0
    available_disk_bytes: int = 0
    estimated_duration_seconds: float | None = None
    valid_records: list[InputImageRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self, include_records: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_records:
            data.pop("valid_records", None)
        return data

    def summary_text(self) -> str:
        dims = (
            f"{self.min_width}x{self.min_height} to {self.max_width}x{self.max_height}"
            if self.min_width is not None
            else "N/A"
        )
        est_out_mb = self.estimated_output_bytes / (1024**2)
        req_mb = self.required_temp_bytes / (1024**2)
        avail_gb = self.available_disk_bytes / (1024**3)
        lines = [
            f"Archive: {Path(self.input_zip).name} ({self.archive_size_bytes / (1024**2):.2f} MB)",
            f"Files scanned: {self.total_files} | Valid images: {self.supported_count} | "
            f"Unsupported skipped: {self.skipped_count} | Corrupted: {self.corrupted_count}",
            f"Dimensions: {dims} | Color modes: {dict(self.color_mode_counts)}",
            f"Estimated output size: {est_out_mb:.1f} MB | Required workspace: {req_mb:.1f} MB | "
            f"Free disk: {avail_gb:.2f} GB",
        ]
        if self.estimated_duration_seconds is not None:
            lines.append(f"Estimated runtime: ~{self.estimated_duration_seconds:.1f} s")
        if self.skipped_count or self.corrupted_count:
            lines.append(
                f"The ZIP contains {self.skipped_count} unsupported files and "
                f"{self.corrupted_count} corrupted images. These files will be skipped unless you cancel the job."
            )
        if self.duplicate_paths:
            lines.append(
                f"Detected {len(self.duplicate_paths)} duplicate logical path(s) in archive (ignored duplicates)."
            )
        return "\n".join(lines)


def estimate_processing_seconds(
    valid_records: list[InputImageRecord],
    *,
    profile: ModelProfile | None,
    device: str = "cuda",
    strength: float = 0.0,
    inference_steps: int = 20,
) -> float:
    """Rough conservative throughput estimate based on image pixels, device, and mode."""
    if not valid_records:
        return 0.0
    total_mp = sum((r.input_width * r.input_height) / 1_000_000.0 for r in valid_records)
    mode = profile.mode if profile else ("vae_encode_decode" if strength == 0.0 else "img2img")
    if mode == "vae_encode_decode":
        sec_per_mp = 0.35 if device == "cuda" else 6.0
        overhead = 0.15
    else:
        eff_steps = max(1, int(round(inference_steps * max(strength, 0.05))))
        sec_per_mp = (0.18 * eff_steps) if device == "cuda" else (4.0 * eff_steps)
        if profile and profile.id.startswith("sdxl"):
            sec_per_mp *= 2.2
        overhead = 0.35
    return round(total_mp * sec_per_mp + len(valid_records) * overhead, 2)


def validate_zip_dataset(
    zip_path: Path,
    extract_dir: Path,
    *,
    profile: ModelProfile | None = None,
    image_policy: str = "pad_to_multiple_of_8",
    output_format: str = "png",
    max_archive_size_mb: int = 2048,
    max_extracted_size_mb: int = 8192,
    max_image_pixels: int = 89_478_485,
    device: str = "cuda",
    strength: float = 0.0,
    inference_steps: int = 20,
) -> DatasetValidationReport:
    """Extract a dataset ZIP safely and validate every image into a preflight report."""
    skipped_incompatible: list[str] = []
    extracted, duplicate_paths, extracted_bytes = extract_zip_safely(
        zip_path,
        extract_dir,
        max_archive_size_mb=max_archive_size_mb,
        max_extracted_size_mb=max_extracted_size_mb,
        skip_incompatible_entries=True,
        skipped_out=skipped_incompatible,
    )

    archive_size = zip_path.stat().st_size
    unsupported: list[str] = list(skipped_incompatible)
    corrupted: list[dict[str, str]] = []
    valid_records: list[InputImageRecord] = []
    color_counts: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    warnings: list[str] = []

    sample_idx = 0
    for entry in extracted:
        ext = Path(entry.logical_relative_path).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            unsupported.append(entry.logical_relative_path)
            continue

        try:
            img, meta = load_and_normalize_image(
                entry.extracted_path, max_pixels=max_image_pixels
            )
            if (
                profile is not None
                and image_policy != "resize"
                and (meta.input_width > profile.max_dimension or meta.input_height > profile.max_dimension)
            ):
                raise ImageValidationError(
                    f"Dimensions {meta.input_width}x{meta.input_height} exceed profile max "
                    f"{profile.max_dimension}px under policy '{image_policy}'."
                )
            img.close()
        except ImageValidationError as exc:
            corrupted.append(
                {
                    "path": entry.logical_relative_path,
                    "error_type": type(exc).__name__,
                    "error_message": exc.user_message,
                }
            )
            continue

        sample_idx += 1
        sha = compute_sha256_file(entry.extracted_path)
        sample_id = format_sample_id(sample_idx)
        parent_id = derive_parent_id(sha)
        color_counts[meta.original_mode] += 1
        widths.append(meta.input_width)
        heights.append(meta.input_height)

        valid_records.append(
            InputImageRecord(
                sample_id=sample_id,
                parent_id=parent_id,
                original_filename=Path(entry.logical_relative_path).name,
                original_relative_path=entry.logical_relative_path,
                extracted_path=str(entry.extracted_path),
                input_width=meta.input_width,
                input_height=meta.input_height,
                original_mode=meta.original_mode,
                input_format=meta.input_format,
                had_alpha=meta.had_alpha,
                exif_transposed=meta.exif_transposed,
                file_size_bytes=entry.uncompressed_size,
                original_sha256=sha,
            )
        )

    # Output size estimation: PNG lossless RGB ~1.8 bytes/px; JPEG ~0.4 bytes/px.
    total_pixels = sum(r.input_width * r.input_height for r in valid_records)
    bytes_per_px = 1.8 if output_format.lower() == "png" else 0.45
    estimated_output = int(total_pixels * bytes_per_px)
    required_temp = extracted_bytes + estimated_output + 64 * 1024 * 1024
    free_disk = shutil.disk_usage(extract_dir.resolve()).free
    est_duration = estimate_processing_seconds(
        valid_records,
        profile=profile,
        device=device,
        strength=strength,
        inference_steps=inference_steps,
    )

    if skipped_incompatible:
        warnings.append(
            f"Skipped {len(skipped_incompatible)} incompatible or unreadable archive entry(ies): "
            f"{', '.join(skipped_incompatible[:5])}"
        )
    if unsupported or corrupted:
        warnings.append(
            f"The ZIP contains {len(unsupported)} unsupported files and "
            f"{len(corrupted)} corrupted images. These files will be skipped unless you cancel the job."
        )
    if duplicate_paths:
        warnings.append(
            f"Ignored {len(duplicate_paths)} duplicate logical path(s): {', '.join(duplicate_paths[:5])}"
        )

    return DatasetValidationReport(
        input_zip=str(zip_path),
        archive_size_bytes=archive_size,
        extracted_size_bytes=extracted_bytes,
        total_files=len(extracted) + len(skipped_incompatible),
        supported_count=len(valid_records),
        skipped_count=len(unsupported),
        corrupted_count=len(corrupted),
        duplicate_count=len(duplicate_paths),
        min_width=min(widths) if widths else None,
        max_width=max(widths) if widths else None,
        min_height=min(heights) if heights else None,
        max_height=max(heights) if heights else None,
        color_mode_counts=dict(color_counts),
        unsupported_files=unsupported,
        corrupted_images=corrupted,
        duplicate_paths=duplicate_paths,
        estimated_output_bytes=estimated_output,
        required_temp_bytes=required_temp,
        available_disk_bytes=free_disk,
        estimated_duration_seconds=est_duration,
        valid_records=valid_records,
        warnings=warnings,
    )


def save_input_manifest(records: list[InputImageRecord], path: Path) -> Path:
    """Atomically save validated input records to input_manifest.csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INPUT_MANIFEST_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_dict())
    atomic_replace(tmp, path)
    return path


def load_input_manifest(path: Path) -> list[InputImageRecord]:
    """Load previously validated InputImageRecord entries from input_manifest.csv."""
    records: list[InputImageRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(
                InputImageRecord(
                    sample_id=row["sample_id"],
                    parent_id=row["parent_id"],
                    original_filename=row["original_filename"],
                    original_relative_path=row["original_relative_path"],
                    extracted_path=row["extracted_path"],
                    input_width=int(row["input_width"]),
                    input_height=int(row["input_height"]),
                    original_mode=row["original_mode"],
                    input_format=row["input_format"],
                    had_alpha=row["had_alpha"].lower() == "true",
                    exif_transposed=row["exif_transposed"].lower() == "true",
                    file_size_bytes=int(row["file_size_bytes"]),
                    original_sha256=row["original_sha256"],
                )
            )
    return records
