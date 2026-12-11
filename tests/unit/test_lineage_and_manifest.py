"""Unit tests for parent lineage, seed derivation, naming, and manifest serialization."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from launderlab.dataset.lineage import (
    build_variant_tag,
    derive_parent_id,
    derive_sample_seed,
    format_output_filename,
    format_sample_id,
    sanitize_token,
)
from launderlab.dataset.manifest import (
    MANIFEST_COLUMNS,
    ManifestRecord,
    load_manifest_jsonl,
    write_manifest_atomic,
)


def test_parent_id_is_stable_across_variants() -> None:
    sha = "a" * 64
    p1 = derive_parent_id(sha)
    p2 = derive_parent_id(sha.upper())
    assert p1 == p2
    assert p1 == f"fam_{'a' * 16}"


def test_seed_derivation_fixed_and_derived() -> None:
    data = b"sample-image-bytes"
    s_fixed = derive_sample_seed(data, "sd15_img2img", 0.10, 42, seed_policy="fixed")
    assert s_fixed == 42

    s1 = derive_sample_seed(data, "sd15_img2img", 0.10, 12345, seed_policy="derived")
    s2 = derive_sample_seed(data, "sd15_img2img", 0.10, 12345, seed_policy="derived")
    s3 = derive_sample_seed(data, "sd15_img2img", 0.20, 12345, seed_policy="derived")
    s4 = derive_sample_seed(data, "sd21_img2img", 0.10, 12345, seed_policy="derived")
    assert s1 == s2
    assert s1 != s3
    assert s1 != s4
    assert 0 <= s1 <= 0x7FFFFFFF


def test_output_naming_and_sanitization() -> None:
    assert format_sample_id(42) == "sample_000042"
    assert sanitize_token("../../weird name!.png") == "weird_name_.png"

    name = format_output_filename(
        sample_id="sample_000042",
        profile_id="sd15_vae",
        strength=0.0,
        variant="base",
        output_format="png",
    )
    assert name == "sample_000042__sd15_vae__s0.00__base.png"

    pp_tag = build_variant_tag(postprocess_enabled=True, resize_scale=0.5, jpeg_quality=80)
    pp_name = format_output_filename(
        sample_id="sample_000042",
        profile_id="sd15_vae",
        strength=0.0,
        variant=pp_tag,
        output_format="jpeg",
    )
    assert pp_name == "sample_000042__sd15_vae__s0.00__scale0p50_jpeg80.jpg"

    for s_val, tag in [
        (0.05, "s0.05"),
        (0.10, "s0.10"),
        (0.17, "s0.17"),
        (0.20, "s0.20"),
        (0.30, "s0.30"),
        (0.50, "s0.50"),
    ]:
        fname = format_output_filename(
            sample_id="sample_000001",
            profile_id="sd15_img2img",
            strength=s_val,
            variant="base",
            output_format="png",
        )
        assert fname == f"sample_000001__sd15_img2img__{tag}__base.png"


def test_manifest_csv_and_jsonl_roundtrip(tmp_path: Path) -> None:
    rec = ManifestRecord(
        sample_id="sample_000001",
        parent_id="fam_0123456789abcdef",
        original_filename="cat.jpg",
        original_relative_path="animals/cat.jpg",
        output_filename="sample_000001__sd15_vae__s0.00__base.png",
        class_label="laundered_s0",
        mode="vae_encode_decode",
        model_profile="sd15_vae",
        model_id="stabilityai/sd-vae-ft-mse",
        vae_id="stabilityai/sd-vae-ft-mse",
        checkpoint_revision="rev1",
        strength=0.0,
        num_inference_steps=None,
        scheduler=None,
        prompt=None,
        negative_prompt=None,
        seed=None,
        seed_policy="derived",
        latent_mode="mean",
        dtype="float16",
        device="cuda",
        input_width=259,
        input_height=251,
        processed_width=264,
        processed_height=256,
        padding_left=2,
        padding_right=3,
        padding_top=2,
        padding_bottom=3,
        input_format="JPEG",
        output_format="png",
        jpeg_quality=None,
        postprocess_operations=[{"type": "jpeg", "quality": 80}],
        original_sha256="b" * 64,
        output_sha256="c" * 64,
        status="completed",
        job_id="job_test",
    )

    csv_path = tmp_path / "manifest.csv"
    jsonl_path = tmp_path / "manifest.jsonl"
    write_manifest_atomic([rec], csv_path, jsonl_path)

    loaded_jsonl = load_manifest_jsonl(jsonl_path)
    assert len(loaded_jsonl) == 1
    assert loaded_jsonl[0].parent_id == rec.parent_id
    assert loaded_jsonl[0].num_inference_steps is None
    assert loaded_jsonl[0].postprocess_operations == [{"type": "jpeg", "quality": 80}]

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == MANIFEST_COLUMNS
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["scheduler"] == ""
        assert json.loads(rows[0]["postprocess_operations"]) == [{"type": "jpeg", "quality": 80}]
