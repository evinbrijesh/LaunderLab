"""Authoritative manifest schema, serialization (CSV + JSONL), and lookup."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from launderlab.storage.paths import atomic_replace

MANIFEST_COLUMNS = [
    "sample_id",
    "parent_id",
    "original_filename",
    "original_relative_path",
    "output_filename",
    "class_label",
    "mode",
    "model_profile",
    "model_id",
    "vae_id",
    "checkpoint_revision",
    "strength",
    "num_inference_steps",
    "scheduler",
    "prompt",
    "negative_prompt",
    "seed",
    "seed_policy",
    "latent_mode",
    "dtype",
    "device",
    "input_width",
    "input_height",
    "processed_width",
    "processed_height",
    "padding_left",
    "padding_right",
    "padding_top",
    "padding_bottom",
    "input_format",
    "output_format",
    "jpeg_quality",
    "postprocess_operations",
    "original_sha256",
    "output_sha256",
    "status",
    "error_type",
    "error_message",
    "software_version",
    "created_at",
    "job_id",
    "duration_s",
    "mae",
    "psnr",
    "ssim",
]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class ManifestRecord:
    """Single output or failure record written to manifest.csv and manifest.jsonl."""

    sample_id: str
    parent_id: str
    original_filename: str
    original_relative_path: str
    output_filename: str | None
    class_label: str
    mode: str
    model_profile: str
    model_id: str
    vae_id: str
    checkpoint_revision: str | None
    strength: float
    num_inference_steps: int | None
    scheduler: str | None
    prompt: str | None
    negative_prompt: str | None
    seed: int | None
    seed_policy: str
    latent_mode: str | None
    dtype: str
    device: str
    input_width: int
    input_height: int
    processed_width: int | None
    processed_height: int | None
    padding_left: int | None
    padding_right: int | None
    padding_top: int | None
    padding_bottom: int | None
    input_format: str
    output_format: str
    jpeg_quality: int | None
    postprocess_operations: list[dict[str, Any]] = field(default_factory=list)
    original_sha256: str = ""
    output_sha256: str | None = None
    status: str = "completed"
    error_type: str | None = None
    error_message: str | None = None
    software_version: str = "0.1.0"
    created_at: str = field(default_factory=utc_now_iso)
    job_id: str = ""
    duration_s: float | None = None
    mae: float | None = None
    psnr: float | None = None
    ssim: float | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_csv_row(self) -> dict[str, str]:
        raw = asdict(self)
        row: dict[str, str] = {}
        for col in MANIFEST_COLUMNS:
            val = raw.get(col)
            if col == "postprocess_operations":
                row[col] = json.dumps(val or [])
            elif val is None:
                row[col] = ""
            else:
                row[col] = str(val)
        return row

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> ManifestRecord:
        return cls(
            sample_id=str(data["sample_id"]),
            parent_id=str(data["parent_id"]),
            original_filename=str(data["original_filename"]),
            original_relative_path=str(data["original_relative_path"]),
            output_filename=data.get("output_filename"),
            class_label=str(data["class_label"]),
            mode=str(data["mode"]),
            model_profile=str(data["model_profile"]),
            model_id=str(data["model_id"]),
            vae_id=str(data["vae_id"]),
            checkpoint_revision=data.get("checkpoint_revision"),
            strength=float(data["strength"]),
            num_inference_steps=int(data["num_inference_steps"])
            if data.get("num_inference_steps") is not None
            else None,
            scheduler=data.get("scheduler"),
            prompt=data.get("prompt"),
            negative_prompt=data.get("negative_prompt"),
            seed=int(data["seed"]) if data.get("seed") is not None else None,
            seed_policy=str(data["seed_policy"]),
            latent_mode=data.get("latent_mode"),
            dtype=str(data["dtype"]),
            device=str(data["device"]),
            input_width=int(data["input_width"]),
            input_height=int(data["input_height"]),
            processed_width=int(data["processed_width"])
            if data.get("processed_width") is not None
            else None,
            processed_height=int(data["processed_height"])
            if data.get("processed_height") is not None
            else None,
            padding_left=int(data["padding_left"])
            if data.get("padding_left") is not None
            else None,
            padding_right=int(data["padding_right"])
            if data.get("padding_right") is not None
            else None,
            padding_top=int(data["padding_top"])
            if data.get("padding_top") is not None
            else None,
            padding_bottom=int(data["padding_bottom"])
            if data.get("padding_bottom") is not None
            else None,
            input_format=str(data["input_format"]),
            output_format=str(data["output_format"]),
            jpeg_quality=int(data["jpeg_quality"])
            if data.get("jpeg_quality") is not None
            else None,
            postprocess_operations=list(data.get("postprocess_operations") or []),
            original_sha256=str(data.get("original_sha256", "")),
            output_sha256=data.get("output_sha256"),
            status=str(data.get("status", "completed")),
            error_type=data.get("error_type"),
            error_message=data.get("error_message"),
            software_version=str(data.get("software_version", "0.1.0")),
            created_at=str(data.get("created_at", "")),
            job_id=str(data.get("job_id", "")),
            duration_s=float(data["duration_s"]) if data.get("duration_s") is not None else None,
            mae=float(data["mae"]) if data.get("mae") is not None else None,
            psnr=float(data["psnr"]) if data.get("psnr") is not None else None,
            ssim=float(data["ssim"]) if data.get("ssim") is not None else None,
        )


def load_manifest_jsonl(path: Path) -> list[ManifestRecord]:
    """Read manifest records from JSONL, skipping empty lines."""
    if not path.is_file():
        return []
    records: list[ManifestRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(ManifestRecord.from_json_dict(json.loads(stripped)))
    return records


def write_manifest_atomic(
    records: list[ManifestRecord],
    csv_path: Path,
    jsonl_path: Path,
) -> None:
    """Atomically write both manifest.csv and manifest.jsonl ordered by sample_id."""
    ordered = sorted(records, key=lambda r: r.sample_id)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for record in ordered:
            writer.writerow(record.to_csv_row())
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(csv_tmp, csv_path)

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_tmp = jsonl_path.with_suffix(".jsonl.tmp")
    with jsonl_tmp.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(record.to_json_dict(), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(jsonl_tmp, jsonl_path)
