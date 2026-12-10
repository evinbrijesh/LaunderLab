"""Opt-in real model smoke tests (run with LAUNDERLAB_RUN_MODEL_TESTS=1)."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from launderlab.config import JobConfig
from launderlab.dataset.manifest import load_manifest_jsonl
from launderlab.hardware.capability import evaluate_profile_capability
from launderlab.hardware.detector import detect_system_capabilities
from launderlab.jobs.manager import JobManager
from launderlab.models.registry import load_model_registry
from launderlab.packaging.output_zip import verify_output_zip

pytestmark = pytest.mark.model_smoke


@pytest.mark.skipif(
    os.environ.get("LAUNDERLAB_RUN_MODEL_TESTS") != "1",
    reason="Set LAUNDERLAB_RUN_MODEL_TESTS=1 to run real Stable Diffusion model weight smoke tests.",
)
def test_real_sd15_vae_and_img2img_smoke(tmp_path: Path) -> None:
    reg = load_model_registry()
    system = detect_system_capabilities(workspace_dir=tmp_path, registry=reg)

    img = Image.new("RGB", (259, 251), (220, 230, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 240, 230], outline=(30, 70, 170), width=4)
    draw.ellipse([70, 60, 190, 180], fill=(200, 80, 60))
    src_path = tmp_path / "real_sample.png"
    img.save(src_path)

    zpath = tmp_path / "real.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(src_path, arcname="sample/real_sample.png")

    mgr = JobManager(registry=reg)

    # 1. Exact s = 0 VAE encode-decode if sd15_vae weights are cached
    vae_prof = reg.get("sd15_vae")
    if system.model_cache.get("sd15_vae") and system.model_cache["sd15_vae"].cached:
        vae_cap = evaluate_profile_capability(vae_prof, system)
        vae_dir = tmp_path / "job_real_vae"
        vae_cfg = JobConfig(
            input_zip=str(zpath),
            output_dir=str(vae_dir),
            profile="sd15_vae",
            mode="vae_encode_decode",
            strength=0.0,
            dtype=vae_cap.recommended_dtype,
            device=vae_cap.recommended_device,
        )
        mgr.create_job(vae_cfg, job_dir=vae_dir)
        mgr.validate_job(vae_dir, system=system)
        prog_vae, pkg_vae = mgr.run_job(vae_dir, system=system, capability=vae_cap)
        assert prog_vae.state == "completed"
        assert pkg_vae is not None and verify_output_zip(pkg_vae.zip_path).verified
        vae_recs = load_manifest_jsonl(vae_dir / "manifest.jsonl")
        assert vae_recs[0].input_width == 259 and vae_recs[0].input_height == 251
        assert vae_recs[0].processed_width == 264 and vae_recs[0].processed_height == 256

    # 2. Empty-prompt img2img on CUDA if cached
    i2i_prof = reg.get("sd15_img2img")
    i2i_cap = evaluate_profile_capability(i2i_prof, system)
    if (
        not i2i_cap.is_blocked
        and system.model_cache.get("sd15_img2img")
        and system.model_cache["sd15_img2img"].cached
    ):
        i2i_dir = tmp_path / "job_real_i2i"
        i2i_cfg = JobConfig(
            input_zip=str(zpath),
            output_dir=str(i2i_dir),
            profile="sd15_img2img",
            mode="img2img",
            strength=0.10,
            inference_steps=20,
            dtype=i2i_cap.recommended_dtype,
            device=i2i_cap.recommended_device,
        )
        mgr.create_job(i2i_cfg, job_dir=i2i_dir)
        mgr.validate_job(i2i_dir, system=system)
        prog_i2i, pkg_i2i = mgr.run_job(i2i_dir, system=system, capability=i2i_cap)
        assert prog_i2i.state == "completed"
        assert pkg_i2i is not None and verify_output_zip(pkg_i2i.zip_path).verified
