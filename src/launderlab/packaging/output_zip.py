"""Reproducible output ZIP packaging, README.txt generation, and checksum validation."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

from launderlab import __version__
from launderlab.config import JobConfig, classify_strength_band, load_job_config
from launderlab.dataset.image_io import compute_sha256_file
from launderlab.dataset.manifest import load_manifest_jsonl, write_manifest_atomic
from launderlab.errors import JobStateError
from launderlab.jobs.checkpoint import load_progress
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.storage.paths import atomic_replace


@dataclass(frozen=True)
class PackageVerificationResult:
    """Summary of output package integrity verification."""

    zip_path: Path
    image_count: int
    manifest_completed_count: int
    checksum_count: int
    verified: bool


def build_dataset_readme(
    *,
    job_id: str,
    config: JobConfig,
    profile: ModelProfile,
    progress_dict: dict,
    manifest_records: list,
    checkpoint_revision: str | None = None,
) -> str:
    """Build detailed researcher README.txt included inside the output package."""
    semantic_band = classify_strength_band(config.mode, config.strength)
    completed = sum(1 for r in manifest_records if r.status == "completed")
    failed = sum(1 for r in manifest_records if r.status != "completed")
    skipped = int(progress_dict.get("skipped_count", 0))
    hw = progress_dict.get("hardware_summary", {})
    created_at = progress_dict.get("created_at", "")

    if config.mode == "vae_encode_decode":
        semantics_note = (
            "Pure VAE encode-decode laundering at s = 0.00 (no text encoder, U-Net, or scheduler). "
            f"Latent mode: {config.latent_mode}."
        )
    else:
        semantics_note = (
            f"Empty-prompt image-to-image denoising at strength={config.strength:.2f} "
            f"(semantic class: {semantic_band}). Note: strengths > 0.20 represent stronger "
            "editing/stress conditions and should be reported separately from clean laundering."
        )

    repro_cmd = (
        f"python -m launderlab process --input {Path(config.input_zip).name} "
        f"--profile {config.profile} --strength {config.strength:.2f} "
        f"--output runs/{job_id}"
    )

    lines = [
        "LaunderLab Reproducible Dataset Package",
        "======================================",
        "",
        f"Job ID:              {job_id}",
        f"Created At (UTC):    {created_at}",
        f"Application Version: {__version__}",
        "Deployment Mode:     Local-only research dataset generator",
        "",
        "Model & Generation Configuration",
        "--------------------------------",
        f"Model Profile:       {profile.id} ({profile.label})",
        f"Model ID:            {profile.model_id}",
        f"VAE ID:              {profile.vae_id}",
        f"Checkpoint Revision: {checkpoint_revision or config.checkpoint_revision or 'local/default'}",
        f"Processing Mode:     {config.mode}",
        f"Semantic Class:      {semantic_band}",
        f"Strength:            {config.strength:.2f}",
        f"Inference Steps:     {config.inference_steps if config.mode == 'img2img' else 'N/A (VAE-only)'}",
        f"Scheduler:           {config.scheduler or profile.default_scheduler or 'N/A (VAE-only)'}",
        f"Seed Policy:         {config.seed_policy} (job_seed={config.job_seed})",
        "Seed Derivation:     SHA256(original_bytes + '|' + model_profile + '|' + strength + '|' + job_seed) -> 31-bit int",
        f"Image-Size Policy:   {config.image_policy}",
        f"Output Format:       {config.output_format} (jpeg_quality={config.jpeg_quality})",
        f"Post-Processing:     {config.postprocess.to_dict() if hasattr(config.postprocess, 'to_dict') else config.postprocess}",
        "",
        "Mode Semantics",
        "--------------",
        semantics_note,
        "",
        "Dataset Counts",
        "--------------",
        f"Successful Outputs:  {completed}",
        f"Failed Outputs:      {failed}",
        f"Skipped/Unsupported: {skipped}",
        "",
        "Hardware Summary",
        "----------------",
        f"OS / Platform:       {hw.get('platform_str', 'unknown')}",
        f"Python / PyTorch:    {hw.get('python_version', 'unknown')} / {hw.get('pytorch_version', 'unknown')}",
        f"GPU:                 {hw.get('gpu_name', 'CPU-only')} (VRAM total={hw.get('vram_total_gb')} GB)",
        f"Requested Device:    {config.device} | Dtype: {config.dtype}",
        "",
        "Reproducibility & Dataset Splitting Guidance",
        "--------------------------------------------",
        "- Every output has a deterministic `parent_id` (`fam_<sha256[:16]>` of original image bytes).",
        "- Do NOT scatter samples sharing the same `parent_id` across train/val/test splits.",
        "- Exact pixel-level reproducibility is expected only when deterministic algorithms and",
        "  identical software/PyTorch/CUDA/model checkpoint versions are used.",
        "",
        "Licence Reminders",
        "-----------------",
        f"- Model licence: {profile.license_note or 'See upstream model repository licence terms.'}",
        "- Researchers remain responsible for complying with source dataset and model licences.",
        "",
        "Reproduction Command",
        "--------------------",
        repro_cmd,
        "",
    ]
    return "\n".join(lines)


def package_job_output(
    job_dir: Path,
    *,
    output_zip_path: Path | None = None,
    registry: ModelRegistry | None = None,
) -> PackageVerificationResult:
    """Verify manifest/image consistency and assemble laundered_dataset.zip atomically."""
    job_dir = job_dir.resolve()
    config_path = job_dir / "job_config.yaml"
    progress_path = job_dir / "progress.json"
    jsonl_path = job_dir / "manifest.jsonl"
    csv_path = job_dir / "manifest.csv"
    images_dir = job_dir / "outputs" / "images"
    log_path = job_dir / "logs" / "processing.log"

    if not config_path.is_file():
        raise JobStateError(f"Missing job_config.yaml in {job_dir}")
    if not progress_path.is_file():
        raise JobStateError(f"Missing progress.json in {job_dir}")

    reg = registry or load_model_registry()
    config = load_job_config(config_path, registry=reg)
    profile = reg.get(config.profile)
    progress = load_progress(progress_path)
    records = load_manifest_jsonl(jsonl_path)

    # Ensure both manifest.csv and manifest.jsonl exist and are synchronized.
    write_manifest_atomic(records, csv_path, jsonl_path)

    completed_records = {r.output_filename: r for r in records if r.status == "completed"}
    if not images_dir.is_dir():
        images_dir.mkdir(parents=True, exist_ok=True)

    actual_files = sorted(
        [
            p
            for p in images_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp")
        ],
        key=lambda p: p.name,
    )

    actual_names = {p.name for p in actual_files}
    expected_names = {name for name in completed_records if name}

    missing_files = expected_names - actual_names
    if missing_files:
        raise JobStateError(
            f"Cannot package job '{progress.job_id}': {len(missing_files)} image(s) listed in "
            f"manifest are missing on disk (e.g. {sorted(missing_files)[:3]})."
        )

    untracked_files = actual_names - expected_names
    if untracked_files:
        raise JobStateError(
            f"Cannot package job '{progress.job_id}': {len(untracked_files)} image(s) in "
            f"outputs/images have no completed manifest row (e.g. {sorted(untracked_files)[:3]})."
        )

    for img_path in actual_files:
        rec = completed_records[img_path.name]
        actual_sha = compute_sha256_file(img_path)
        if actual_sha != rec.output_sha256:
            raise JobStateError(
                f"Checksum mismatch for packaged image '{img_path.name}': "
                f"expected {rec.output_sha256}, got {actual_sha}."
            )

    revision = next((r.checkpoint_revision for r in records if r.checkpoint_revision), None)
    readme_text = build_dataset_readme(
        job_id=progress.job_id,
        config=config,
        profile=profile,
        progress_dict=progress.to_dict(),
        manifest_records=records,
        checkpoint_revision=revision,
    )
    readme_path = job_dir / "README.txt"
    readme_tmp = job_dir / ".README.txt.tmp"
    readme_tmp.write_text(readme_text, encoding="utf-8")
    atomic_replace(readme_tmp, readme_path)

    if not log_path.is_file():
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

    # Assemble staging list of (archive_rel_path, source_path)
    package_entries: list[tuple[str, Path]] = []
    for img_path in actual_files:
        package_entries.append((f"images/{img_path.name}", img_path))
    package_entries.append(("manifest.csv", csv_path))
    package_entries.append(("manifest.jsonl", jsonl_path))
    package_entries.append(("job_config.yaml", config_path))
    package_entries.append(("README.txt", readme_path))
    package_entries.append(("logs/processing.log", log_path))

    checksum_lines: list[str] = []
    for arc_name, src_path in sorted(package_entries, key=lambda item: item[0]):
        digest = compute_sha256_file(src_path)
        checksum_lines.append(f"{digest}  {arc_name}")

    checksums_path = job_dir / "checksums.sha256"
    checksums_tmp = job_dir / ".checksums.sha256.tmp"
    checksums_tmp.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    atomic_replace(checksums_tmp, checksums_path)

    target_zip = (output_zip_path or (job_dir / "laundered_dataset.zip")).resolve()
    target_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = target_zip.with_name(f".{target_zip.name}.tmp")

    with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_name, src_path in package_entries:
            zf.write(src_path, arcname=arc_name)
        zf.write(checksums_path, arcname="checksums.sha256")

    atomic_replace(tmp_zip, target_zip)

    return PackageVerificationResult(
        zip_path=target_zip,
        image_count=len(actual_files),
        manifest_completed_count=len(completed_records),
        checksum_count=len(checksum_lines),
        verified=True,
    )


def verify_output_zip(zip_path: Path) -> PackageVerificationResult:
    """Verify an exported laundered_dataset.zip archive against its checksums and manifests."""
    import csv
    import hashlib
    import json

    if not zip_path.is_file():
        raise JobStateError(f"Output ZIP does not exist: {zip_path}")

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        names = set(zf.namelist())
        required = {
            "manifest.csv",
            "manifest.jsonl",
            "job_config.yaml",
            "README.txt",
            "checksums.sha256",
            "logs/processing.log",
        }
        missing = required - names
        if missing:
            raise JobStateError(f"Output ZIP is missing required file(s): {sorted(missing)}")

        checksums_raw = zf.read("checksums.sha256").decode("utf-8")
        checksum_map: dict[str, str] = {}
        for line_no, line in enumerate(checksums_raw.splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                raise JobStateError(
                    f"Malformed checksums.sha256 line {line_no}: expected '<sha256>  <path>'."
                )
            digest, rel_path = parts
            if len(digest) != 64 or not all(ch in "0123456789abcdefABCDEF" for ch in digest):
                raise JobStateError(
                    f"Invalid SHA-256 digest on checksums.sha256 line {line_no}: '{digest}'."
                )
            if not rel_path:
                raise JobStateError(
                    f"Missing file path on checksums.sha256 line {line_no}."
                )
            checksum_map[rel_path] = digest.lower()

        for rel_path, expected_sha in checksum_map.items():
            if rel_path not in names:
                raise JobStateError(f"Checksum entry missing from ZIP: {rel_path}")
            actual_sha = hashlib.sha256(zf.read(rel_path)).hexdigest()
            if actual_sha != expected_sha:
                raise JobStateError(
                    f"ZIP checksum mismatch for '{rel_path}': expected {expected_sha}, got {actual_sha}."
                )

        jsonl_records = [
            json.loads(line)
            for line in zf.read("manifest.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
        csv_rows = list(csv.DictReader(zf.read("manifest.csv").decode("utf-8").splitlines()))
        if len(jsonl_records) != len(csv_rows):
            raise JobStateError("manifest.csv and manifest.jsonl row counts do not match.")

        image_members = {n for n in names if n.startswith("images/") and not n.endswith("/")}
        completed = [r for r in jsonl_records if r.get("status") == "completed"]
        expected_members = {f"images/{r['output_filename']}" for r in completed}
        if image_members != expected_members:
            raise JobStateError(
                f"Packaged images mismatch manifest completed records: "
                f"extra={image_members - expected_members}, missing={expected_members - image_members}"
            )
        for rec in completed:
            member = f"images/{rec['output_filename']}"
            if checksum_map.get(member) != rec["output_sha256"]:
                raise JobStateError(f"Manifest hash mismatch for {member}")

    return PackageVerificationResult(
        zip_path=zip_path,
        image_count=len(image_members),
        manifest_completed_count=len(completed),
        checksum_count=len(checksum_map),
        verified=True,
    )
