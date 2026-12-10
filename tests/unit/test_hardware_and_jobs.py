"""Unit tests for hardware capability rules, dry-run, job states, and resume verification."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from launderlab.dataset.image_io import compute_sha256_file, save_image_atomic
from launderlab.dataset.manifest import ManifestRecord
from launderlab.dataset.validator import InputImageRecord
from launderlab.errors import JobStateError
from launderlab.hardware.capability import evaluate_profile_capability
from launderlab.hardware.detector import ModelCacheEntry, SystemCapabilities
from launderlab.hardware.dry_run import DryRunResult, run_profile_dry_run
from launderlab.jobs.checkpoint import load_progress, save_progress_atomic, verify_completed_sample
from launderlab.jobs.state import JobProgress
from launderlab.models.registry import load_model_registry


def _make_system(
    *,
    cuda_available: bool = True,
    gpu_name: str | None = "Test GPU",
    vram_total_gb: float | None = 8.0,
    vram_free_gb: float | None = 7.5,
    ram_available_gb: float = 12.0,
) -> SystemCapabilities:
    pkgs = {
        m: {"installed": True, "version": "1.0"}
        for m in ("torch", "diffusers", "transformers", "accelerate", "PIL", "numpy", "yaml")
    }
    return SystemCapabilities(
        os_name="Linux",
        os_release="6.x",
        platform_str="Linux-x86_64",
        python_version="3.12.14",
        pytorch_version="2.10.0",
        cuda_available=cuda_available,
        cuda_version="12.8" if cuda_available else None,
        gpu_count=1 if cuda_available else 0,
        gpu_name=gpu_name if cuda_available else None,
        gpu_compute_capability="sm_86" if cuda_available else None,
        gpu_arch_list=["sm_86", "sm_120"] if cuda_available else [],
        cuda_kernel_compatible=cuda_available,
        vram_total_gb=vram_total_gb if cuda_available else None,
        vram_free_gb=vram_free_gb if cuda_available else None,
        vram_source="pynvml" if cuda_available else None,
        ram_total_gb=16.0,
        ram_available_gb=ram_available_gb,
        cpu_count=8,
        workspace_path="/tmp/runs",
        workspace_writable=True,
        disk_total_gb=100.0,
        disk_free_gb=50.0,
        packages=pkgs,
        image_library_support={"PNG": True},
        model_cache={
            "sd15_vae": ModelCacheEntry("sd15_vae", "stabilityai/sd-vae-ft-mse", "stabilityai/sd-vae-ft-mse", True, None, None),
        },
    )


def test_hardware_capability_policies() -> None:
    reg = load_model_registry()

    # CPU-only blocks img2img, restricts VAE
    cpu_sys = _make_system(cuda_available=False)
    assert evaluate_profile_capability(reg.get("sd15_vae"), cpu_sys).status == "available_with_restrictions"
    img2img_cpu = evaluate_profile_capability(reg.get("sd15_img2img"), cpu_sys)
    assert img2img_cpu.status == "blocked"
    assert "CUDA is unavailable" in img2img_cpu.reason

    # 4 GB GPU restricts sd15_img2img and blocks sdxl_img2img
    gpu_4gb = _make_system(vram_total_gb=4.0, vram_free_gb=3.8)
    cap_15 = evaluate_profile_capability(reg.get("sd15_img2img"), gpu_4gb)
    assert cap_15.status == "available_with_restrictions"
    assert cap_15.use_cpu_offload is True
    assert cap_15.recommended_batch_size == 1
    assert evaluate_profile_capability(reg.get("sdxl_img2img"), gpu_4gb).status == "blocked"

    # 8 GB GPU marks sd15_vae available and sdxl_img2img experimental
    gpu_8gb = _make_system(vram_total_gb=8.0, vram_free_gb=7.5)
    assert evaluate_profile_capability(reg.get("sd15_vae"), gpu_8gb).status == "available"
    assert evaluate_profile_capability(reg.get("sdxl_img2img"), gpu_8gb).status == "experimental"

    # Failed OOM dry-run blocks even an otherwise available profile
    failed_dr = DryRunResult(
        profile_id="sd15_vae",
        passed=False,
        skipped=False,
        device="cuda",
        dtype="float16",
        resolution=512,
        peak_vram_gb=7.9,
        duration_s=0.5,
        reason="The selected profile is blocked because the dry-run exceeded the available VRAM.",
        oom_detected=True,
    )
    assert evaluate_profile_capability(reg.get("sd15_vae"), gpu_8gb, dry_run=failed_dr).status == "blocked"


def test_dry_run_with_mock_runner_records_pass_and_oom() -> None:
    reg = load_model_registry()
    prof = reg.get("sd15_vae")
    cpu_sys = _make_system(cuda_available=False)

    class OkRunner:
        def run_image(self, image, **_kwargs):
            return image

        def unload(self):
            pass

    res_ok = run_profile_dry_run(prof, cpu_sys, runner_factory=lambda *_: OkRunner())
    assert res_ok.passed is True
    assert res_ok.skipped is False

    class OomRunner:
        def run_image(self, image, **_kwargs):
            raise RuntimeError("CUDA out of memory while allocating tensor")

        def unload(self):
            pass

    res_oom = run_profile_dry_run(prof, cpu_sys, runner_factory=lambda *_: OomRunner())
    assert res_oom.passed is False
    assert res_oom.oom_detected is True
    assert "exceeded the available VRAM" in res_oom.reason


def test_job_state_transitions_and_atomic_progress(tmp_path: Path) -> None:
    prog = JobProgress(job_id="job_test_001")
    prog.transition("validated", "checked zip")
    prog.transition("waiting_for_confirmation", "ready")
    prog.transition("running", "started")
    prog.transition("cancelled", "user cancelled")
    prog.transition("running", "resumed")
    prog.transition("completed", "done")
    assert len(prog.state_transitions) == 6

    with pytest.raises(JobStateError):
        prog.transition("validated", "invalid backward transition")

    pfile = tmp_path / "progress.json"
    save_progress_atomic(prog, pfile)
    loaded = load_progress(pfile)
    assert loaded.job_id == "job_test_001"
    assert loaded.state == "completed"


def test_resume_checkpoint_verification(tmp_path: Path) -> None:
    out_path = tmp_path / "sample_000001__sd15_vae__s0.00__base.png"
    save_image_atomic(Image.new("RGB", (64, 64), (10, 20, 30)), out_path)
    out_sha = compute_sha256_file(out_path)

    in_rec = InputImageRecord(
        sample_id="sample_000001",
        parent_id="fam_" + "a" * 16,
        original_filename="img.png",
        original_relative_path="img.png",
        extracted_path=str(tmp_path / "img.png"),
        input_width=64,
        input_height=64,
        original_mode="RGB",
        input_format="PNG",
        had_alpha=False,
        exif_transposed=False,
        file_size_bytes=100,
        original_sha256="a" * 64,
    )
    man_rec = ManifestRecord(
        sample_id="sample_000001",
        parent_id="fam_" + "a" * 16,
        original_filename="img.png",
        original_relative_path="img.png",
        output_filename=out_path.name,
        class_label="laundered_s0",
        mode="vae_encode_decode",
        model_profile="sd15_vae",
        model_id="stabilityai/sd-vae-ft-mse",
        vae_id="stabilityai/sd-vae-ft-mse",
        checkpoint_revision="rev",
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
        input_width=64,
        input_height=64,
        processed_width=64,
        processed_height=64,
        padding_left=0,
        padding_right=0,
        padding_top=0,
        padding_bottom=0,
        input_format="PNG",
        output_format="png",
        jpeg_quality=None,
        original_sha256="a" * 64,
        output_sha256=out_sha,
        status="completed",
        job_id="job_1",
    )

    ok, _ = verify_completed_sample(in_rec, out_path, {"sample_000001": man_rec})
    assert ok is True

    # Tamper with file -> hash mismatch detected
    out_path.write_bytes(b"corrupted")
    ok_bad, reason = verify_completed_sample(in_rec, out_path, {"sample_000001": man_rec})
    assert ok_bad is False
    assert "mismatch" in reason
