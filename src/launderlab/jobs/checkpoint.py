"""Atomic progress checkpointing and strict resume verification."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from launderlab.dataset.image_io import compute_sha256_file
from launderlab.dataset.manifest import ManifestRecord
from launderlab.dataset.validator import InputImageRecord
from launderlab.errors import JobStateError
from launderlab.jobs.state import JobProgress
from launderlab.storage.paths import atomic_replace


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON payload atomically using temporary file + fsync + retry-safe replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(tmp, path)


def save_progress_atomic(progress: JobProgress, progress_path: Path) -> None:
    """Persist JobProgress atomically to progress.json and sibling state.json summary."""
    payload = progress.to_dict()
    write_json_atomic(progress_path, payload)
    state_summary = {
        "job_id": progress.job_id,
        "state": progress.state,
        "created_at": progress.created_at,
        "updated_at": progress.updated_at,
        "total_images": progress.total_images,
        "completed_count": progress.completed_count,
        "failed_count": progress.failed_count,
        "skipped_count": progress.skipped_count,
        "remaining_count": progress.remaining_count,
        "final_zip_path": progress.final_zip_path,
        "error_message": progress.error_message,
    }
    write_json_atomic(progress_path.parent / "state.json", state_summary)


def load_progress(progress_path: Path) -> JobProgress:
    """Load JobProgress from progress.json."""
    if not progress_path.is_file():
        raise JobStateError(f"Job progress file not found: {progress_path}")
    try:
        raw = json.loads(progress_path.read_text(encoding="utf-8"))
        return JobProgress.from_dict(raw)
    except Exception as exc:
        raise JobStateError(f"Corrupted progress file {progress_path}: {exc}") from exc


def verify_completed_sample(
    input_record: InputImageRecord,
    expected_output_path: Path,
    manifest_by_sample: dict[str, ManifestRecord],
) -> tuple[bool, str]:
    """Verify whether an existing output satisfies all resume integrity checks.

    Checks:
    1. Output file exists and is non-empty.
    2. Manifest row exists with status='completed' and matching output_filename & original_sha256.
    3. Output file SHA-256 matches recorded manifest output_sha256.
    4. Output image decodes cleanly via Pillow.
    """
    if not expected_output_path.is_file() or expected_output_path.stat().st_size == 0:
        return False, "output file missing or empty"

    record = manifest_by_sample.get(input_record.sample_id)
    if record is None:
        return False, "manifest row missing"
    if record.status != "completed":
        return False, f"manifest status is '{record.status}'"
    if record.output_filename != expected_output_path.name:
        return False, "output filename mismatch"
    if record.original_sha256 != input_record.original_sha256:
        return False, "input SHA-256 changed"
    if not record.output_sha256:
        return False, "manifest missing output_sha256"

    actual_sha = compute_sha256_file(expected_output_path)
    if actual_sha != record.output_sha256:
        return False, "output SHA-256 mismatch"

    try:
        with Image.open(expected_output_path) as img:
            img.verify()
        with Image.open(expected_output_path) as img:
            img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"output image undecodable: {exc}"

    return True, "valid completed output verified"
