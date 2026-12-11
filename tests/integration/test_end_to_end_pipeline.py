"""Integration tests covering VAE, img2img, ZIP datasets, failure isolation, cancel/resume, and packaging."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from launderlab.cli import main as cli_main
from launderlab.config import AppSettings, JobConfig, PostprocessConfig
from launderlab.dataset.manifest import load_manifest_jsonl
from launderlab.errors import HardwareBlockedError, JobStateError, LaunderLabError
from launderlab.hardware.capability import evaluate_profile_capability
from launderlab.hardware.detector import SystemCapabilities
from launderlab.jobs.manager import JobManager
from launderlab.jobs.processor import JobControl
from launderlab.metrics.difference import generate_difference_map
from launderlab.models.img2img_runner import Img2ImgRunner
from launderlab.models.registry import load_model_registry
from launderlab.models.vae_runner import VaeRunner
from launderlab.packaging.output_zip import verify_output_zip


class FakeLatentDist:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.mean = tensor

    def sample(self, generator=None) -> torch.Tensor:
        del generator
        return self.mean + 0.01


class FakeAutoencoderKL(torch.nn.Module):
    """Tiny deterministic PyTorch module mimicking Diffusers AutoencoderKL interface."""

    def __init__(self, scaling_factor: float = 0.18215) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            scaling_factor=scaling_factor,
            shift_factor=0.0,
            _commit_hash="fake-vae-rev",
        )
        self.slicing_enabled = False

    def enable_slicing(self) -> None:
        self.slicing_enabled = True

    def encode(self, x: torch.Tensor):
        # Downsample 8x like SD VAE latent space
        lat = x[:, :, ::8, ::8]
        return SimpleNamespace(latent_dist=FakeLatentDist(lat))

    def decode(self, z: torch.Tensor):
        # Upsample 8x and add subtle reconstruction trace
        out = z.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
        out = (out * 0.96).clamp(-1.0, 1.0)
        return SimpleNamespace(sample=out)


class FakeImg2ImgPipeline:
    """Tiny deterministic fake Diffusers img2img pipeline recording call arguments."""

    class DDIMScheduler:
        def __init__(self) -> None:
            self.config = {"beta_start": 0.00085}

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.scheduler = self.DDIMScheduler()

    def __call__(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        image: Image.Image,
        strength: float,
        num_inference_steps: int,
        generator: torch.Generator,
        output_type: str,
    ):
        self.calls.append(
            {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "size": image.size,
                "strength": strength,
                "steps": num_inference_steps,
                "seed": generator.initial_seed(),
                "output_type": output_type,
            }
        )
        arr = np.asarray(image, dtype=np.int16)
        shifted = np.clip(arr - int(round(strength * 20)), 0, 255).astype(np.uint8)
        return SimpleNamespace(images=[Image.fromarray(shifted, mode="RGB")])


def _make_sample_image(w: int, h: int, color: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (w, h), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([4, 4, w - 5, h - 5], outline=(255 - color[0], 40, 200), width=2)
    return img


def _make_cpu_system(tmp_path: Path) -> SystemCapabilities:
    pkgs = {
        m: {"installed": True, "version": "1.0"}
        for m in ("torch", "diffusers", "transformers", "accelerate", "PIL", "numpy", "yaml")
    }
    return SystemCapabilities(
        os_name="Linux",
        os_release="6.x",
        platform_str="Linux-x86_64",
        python_version="3.12.14",
        pytorch_version=torch.__version__,
        cuda_available=False,
        cuda_version=None,
        gpu_count=0,
        gpu_name=None,
        gpu_compute_capability=None,
        gpu_arch_list=[],
        cuda_kernel_compatible=False,
        vram_total_gb=None,
        vram_free_gb=None,
        vram_source=None,
        ram_total_gb=16.0,
        ram_available_gb=12.0,
        cpu_count=4,
        workspace_path=str(tmp_path),
        workspace_writable=True,
        disk_total_gb=100.0,
        disk_free_gb=50.0,
        packages=pkgs,
        image_library_support={"PNG": True},
        model_cache={},
    )


def _make_gpu_system(tmp_path: Path) -> SystemCapabilities:
    sys_info = _make_cpu_system(tmp_path)
    sys_info.cuda_available = True
    sys_info.cuda_version = "12.8"
    sys_info.gpu_count = 1
    sys_info.gpu_name = "Mock RTX 5050"
    sys_info.gpu_compute_capability = "sm_120"
    sys_info.cuda_kernel_compatible = True
    sys_info.vram_total_gb = 8.0
    sys_info.vram_free_gb = 7.6
    sys_info.vram_source = "mock"
    return sys_info


def _build_test_zip(tmp_path: Path, *, include_bad: bool = False) -> Path:
    src_dir = tmp_path / "raw_src"
    src_dir.mkdir(parents=True, exist_ok=True)
    files = [
        ("a/img1.png", (131, 123), (80, 140, 200)),
        ("a/nested/img2.jpg", (128, 128), (200, 90, 70)),
        ("b/img3.webp", (140, 120), (50, 190, 110)),
        ("b/sub/img4.bmp", (128, 136), (170, 170, 60)),
        ("c/img5.png", (135, 129), (120, 60, 210)),
    ]
    zpath = tmp_path / "dataset.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for rel, (w, h), color in files:
            p = src_dir / Path(rel).name
            _make_sample_image(w, h, color).save(p)
            zf.write(p, arcname=rel)
        if include_bad:
            zf.writestr("docs/notes.txt", b"not an image")
            zf.writestr("bad/corrupt.png", b"\x89PNG\r\n\x1a\nbadbytes")
    return zpath


def test_one_image_vae_and_img2img_share_parent_lineage(tmp_path: Path) -> None:
    reg = load_model_registry()
    gpu_sys = _make_gpu_system(tmp_path)

    zpath = tmp_path / "one.zip"
    img_path = tmp_path / "photo.png"
    _make_sample_image(131, 123, (100, 150, 200)).save(img_path)
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(img_path, arcname="orig/photo.png")

    settings = AppSettings(workspace_dir=str(tmp_path / "ws"))
    mgr = JobManager(settings=settings, registry=reg)

    # 1) Run s = 0 VAE job
    vae_job = tmp_path / "ws" / "job_vae"
    vae_cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(vae_job),
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.0,
        dtype="float32",
        device="cpu",
    )
    mgr.create_job(vae_cfg, job_dir=vae_job)
    mgr.validate_job(vae_job, system=gpu_sys)
    vae_runner = VaeRunner(
        reg.get("sd15_vae"), device="cpu", dtype="float32", vae=FakeAutoencoderKL()
    )
    prog_vae, pkg_vae = mgr.run_job(vae_job, system=gpu_sys, runner_override=vae_runner)
    assert prog_vae.state == "completed"
    assert pkg_vae is not None and verify_output_zip(pkg_vae.zip_path).verified

    vae_manifest = load_manifest_jsonl(vae_job / "manifest.jsonl")
    assert len(vae_manifest) == 1
    r_vae = vae_manifest[0]
    assert r_vae.class_label == "laundered_s0"
    assert r_vae.mode == "vae_encode_decode"
    assert r_vae.strength == 0.0
    assert r_vae.num_inference_steps is None
    assert r_vae.scheduler is None
    assert r_vae.prompt is None
    assert r_vae.input_width == 131 and r_vae.input_height == 123
    assert r_vae.processed_width == 136 and r_vae.processed_height == 128

    # Check difference map generation
    orig_img = Image.open(img_path)
    laun_img = Image.open(vae_job / "outputs" / "images" / r_vae.output_filename)
    assert laun_img.size == (131, 123)
    diff_img, stats = generate_difference_map(orig_img, laun_img)
    assert diff_img.size == (131, 123)
    assert stats["mae"] > 0

    # 2) Run s = 0.10 img2img job on same source image
    i2i_job = tmp_path / "ws" / "job_i2i"
    i2i_cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(i2i_job),
        profile="sd15_img2img",
        mode="img2img",
        strength=0.10,
        inference_steps=20,
        dtype="float32",
        device="cpu",
    )
    mgr.create_job(i2i_cfg, job_dir=i2i_job)
    mgr.validate_job(i2i_job, system=gpu_sys)
    fake_pipe = FakeImg2ImgPipeline()
    i2i_runner = Img2ImgRunner(
        reg.get("sd15_img2img"), device="cpu", dtype="float32", pipeline=fake_pipe
    )
    prog_i2i, pkg_i2i = mgr.run_job(i2i_job, system=gpu_sys, runner_override=i2i_runner)
    assert prog_i2i.state == "completed"
    assert pkg_i2i is not None and verify_output_zip(pkg_i2i.zip_path).verified
    assert len(fake_pipe.calls) == 1
    assert fake_pipe.calls[0]["prompt"] == ""
    assert fake_pipe.calls[0]["negative_prompt"] == ""

    i2i_manifest = load_manifest_jsonl(i2i_job / "manifest.jsonl")
    r_i2i = i2i_manifest[0]
    assert r_i2i.class_label == "laundered_low"
    assert r_i2i.parent_id == r_vae.parent_id  # Family lineage preserved across variants!


def test_five_image_nested_zip_with_bad_files_and_runtime_failure_isolation(tmp_path: Path) -> None:
    reg = load_model_registry()
    cpu_sys = _make_cpu_system(tmp_path)
    zpath = _build_test_zip(tmp_path, include_bad=True)

    settings = AppSettings(workspace_dir=str(tmp_path / "ws"))
    mgr = JobManager(settings=settings, registry=reg)
    job_dir = tmp_path / "ws" / "job_five"
    cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(job_dir),
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.0,
        dtype="float32",
        device="cpu",
    )
    mgr.create_job(cfg, job_dir=job_dir)
    report, _ = mgr.validate_job(job_dir, system=cpu_sys)
    assert report.supported_count == 5
    assert report.skipped_count == 1
    assert report.corrupted_count == 1

    # Simulate runtime failure on the 2nd image only; other 4 must succeed!
    base_runner = VaeRunner(
        reg.get("sd15_vae"), device="cpu", dtype="float32", vae=FakeAutoencoderKL()
    )

    class FlakySecondRunner:
        def __init__(self) -> None:
            self.count = 0

        def load(self) -> None:
            base_runner.load()

        def unload(self) -> None:
            base_runner.unload()

        def run_image(self, image, **kwargs):
            self.count += 1
            if self.count == 2:
                raise RuntimeError("Simulated per-image failure on sample 2")
            return base_runner.run_image(image, **kwargs)

    progress, pkg = mgr.run_job(job_dir, system=cpu_sys, runner_override=FlakySecondRunner())
    assert progress.state == "completed_with_errors"
    assert progress.completed_count == 4
    assert progress.failed_count == 1
    assert pkg is not None
    v_res = verify_output_zip(pkg.zip_path)
    assert v_res.verified is True
    assert v_res.image_count == 4


def test_cancel_and_resume_skips_verified_outputs(tmp_path: Path) -> None:
    reg = load_model_registry()
    cpu_sys = _make_cpu_system(tmp_path)
    zpath = _build_test_zip(tmp_path, include_bad=False)

    settings = AppSettings(workspace_dir=str(tmp_path / "ws"))
    mgr = JobManager(settings=settings, registry=reg)
    job_dir = tmp_path / "ws" / "job_cancel_resume"
    cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(job_dir),
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.0,
        dtype="float32",
        device="cpu",
    )
    mgr.create_job(cfg, job_dir=job_dir)
    mgr.validate_job(job_dir, system=cpu_sys)

    ctrl = JobControl()
    seen_calls: list[str] = []
    base_runner = VaeRunner(
        reg.get("sd15_vae"), device="cpu", dtype="float32", vae=FakeAutoencoderKL()
    )

    class CancellingRunner:
        def load(self) -> None:
            base_runner.load()

        def unload(self) -> None:
            base_runner.unload()

        def run_image(self, image, **kwargs):
            seen_calls.append("run")
            res = base_runner.run_image(image, **kwargs)
            if len(seen_calls) >= 2:
                ctrl.request_cancel()
            return res

    prog_cancelled, pkg_none = mgr.run_job(
        job_dir, system=cpu_sys, control=ctrl, runner_override=CancellingRunner()
    )
    assert prog_cancelled.state == "cancelled"
    assert prog_cancelled.completed_count == 2
    assert pkg_none is None

    # Resume with fresh runner — must skip the 2 valid outputs and process only remaining 3!
    resume_calls: list[str] = []
    resume_base = VaeRunner(
        reg.get("sd15_vae"), device="cpu", dtype="float32", vae=FakeAutoencoderKL()
    )

    class ResumeRunner:
        def load(self) -> None:
            resume_base.load()

        def unload(self) -> None:
            resume_base.unload()

        def run_image(self, image, **kwargs):
            resume_calls.append("run")
            return resume_base.run_image(image, **kwargs)

    prog_resumed, pkg_done = mgr.run_job(
        job_dir, system=cpu_sys, runner_override=ResumeRunner()
    )
    assert prog_resumed.state == "completed"
    assert prog_resumed.completed_count == 5
    assert prog_resumed.resumed_skipped_count == 2
    assert len(resume_calls) == 3
    assert pkg_done is not None and verify_output_zip(pkg_done.zip_path).verified


def test_blocked_profile_cannot_be_started_and_postprocess_preserves_raw(tmp_path: Path) -> None:
    reg = load_model_registry()
    cpu_sys = _make_cpu_system(tmp_path)
    zpath = _build_test_zip(tmp_path, include_bad=False)
    settings = AppSettings(workspace_dir=str(tmp_path / "ws"))
    mgr = JobManager(settings=settings, registry=reg)

    # Blocked img2img on CPU-only host
    blocked_dir = tmp_path / "ws" / "job_blocked"
    blocked_cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(blocked_dir),
        profile="sd15_img2img",
        mode="img2img",
        strength=0.10,
    )
    mgr.create_job(blocked_cfg, job_dir=blocked_dir)
    mgr.validate_job(blocked_dir, system=cpu_sys)
    cap_blocked = evaluate_profile_capability(reg.get("sd15_img2img"), cpu_sys)
    assert cap_blocked.is_blocked
    with pytest.raises(HardwareBlockedError, match="CUDA is unavailable"):
        mgr.run_job(blocked_dir, system=cpu_sys, capability=cap_blocked)

    # Post-processing preserves raw output in outputs/raw_images/
    pp_dir = tmp_path / "ws" / "job_pp"
    pp_cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(pp_dir),
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.0,
        dtype="float32",
        device="cpu",
        postprocess=PostprocessConfig(enabled=True, resize_scale=0.5, jpeg_quality=80),
    )
    mgr.create_job(pp_cfg, job_dir=pp_dir)
    mgr.validate_job(pp_dir, system=cpu_sys)
    vae_runner = VaeRunner(
        reg.get("sd15_vae"), device="cpu", dtype="float32", vae=FakeAutoencoderKL()
    )
    prog_pp, pkg_pp = mgr.run_job(pp_dir, system=cpu_sys, runner_override=vae_runner)
    assert prog_pp.state == "completed"
    assert len(list((pp_dir / "outputs" / "raw_images").glob("*.png"))) == 5
    pp_records = load_manifest_jsonl(pp_dir / "manifest.jsonl")
    assert len(pp_records) == 5
    assert pp_records[0].postprocess_operations[0]["type"] == "resize"
    assert pp_records[0].postprocess_operations[1] == {"type": "jpeg", "quality": 80}
    assert pkg_pp is not None and verify_output_zip(pkg_pp.zip_path).verified


def test_cli_json_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(tmp_path / "cfg_dir"))
    zpath = _build_test_zip(tmp_path, include_bad=True)

    assert cli_main(["doctor", "--workspace", str(tmp_path), "--json"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert "system" in doc_out and "capabilities" in doc_out

    assert cli_main(["list-models", "--workspace", str(tmp_path), "--json"]) == 0
    models_out = json.loads(capsys.readouterr().out)
    assert len(models_out) >= 6

    assert cli_main(["validate", "--input", str(zpath), "--json"]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["supported_count"] == 5
    assert val_out["skipped_count"] == 1
    assert val_out["corrupted_count"] == 1

    assert (
        cli_main(
            [
                "estimate",
                "--input",
                str(zpath),
                "--profile",
                "sd15_vae",
                "--strength",
                "0",
                "--json",
            ]
        )
        == 0
    )
    est_out = json.loads(capsys.readouterr().out)
    assert est_out["profile"] == "sd15_vae"
    assert est_out["estimated_duration_seconds"] >= 0


def test_cli_process_resume_package_and_gradio_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from launderlab.jobs import processor
    from launderlab.ui.gradio_app import build_app

    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(tmp_path / "cfg_dir"))
    zpath = _build_test_zip(tmp_path, include_bad=False)
    job_dir = tmp_path / "cli_job"

    # Patch runner builder to avoid network weight downloads during unit/CI CLI test
    monkeypatch.setattr(
        processor,
        "_build_runner",
        lambda cfg, prof, cap, cache_dir=None: VaeRunner(
            prof, device="cpu", dtype="float32", vae=FakeAutoencoderKL()
        ),
    )

    rc = cli_main(
        [
            "process",
            "--input",
            str(zpath),
            "--profile",
            "sd15_vae",
            "--strength",
            "0",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--output",
            str(job_dir),
            "--json",
        ]
    )
    assert rc == 0
    proc_out = json.loads(capsys.readouterr().out)
    assert proc_out["progress"]["state"] == "completed"
    assert proc_out["package"]["verified"] is True

    # Resume CLI (all 5 valid outputs should be skipped)
    rc_res = cli_main(["resume", "--job", str(job_dir), "--json"])
    assert rc_res == 0
    res_out = json.loads(capsys.readouterr().out)
    assert res_out["progress"]["resumed_skipped_count"] == 5

    # Package & verify-zip CLI
    custom_zip = tmp_path / "exported.zip"
    assert cli_main(["package", "--job", str(job_dir), "--output-zip", str(custom_zip), "--json"]) == 0
    pkg_out = json.loads(capsys.readouterr().out)
    assert pkg_out["verified"] is True

    assert cli_main(["verify-zip", "--zip", str(custom_zip), "--json"]) == 0
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["image_count"] == 5

    # Positional verify-zip path syntax
    assert cli_main(["verify-zip", str(custom_zip), "--json"]) == 0
    v_pos = json.loads(capsys.readouterr().out)
    assert v_pos["verified"] is True

    # Verify shared startup service and 4-tab Gradio UI build cleanly
    from launderlab.config import load_app_settings
    from launderlab.startup_service import list_jobs_rich, run_startup_checks

    ov = run_startup_checks(data_root=tmp_path / "data_root")
    assert ov.system_status_label in {
        "First-run setup",
        "Ready",
        "Limited mode (no models downloaded)",
        "Models missing",
        "Hardware changed — recheck recommended",
    }
    assert isinstance(list_jobs_rich(load_app_settings()), list)
    demo = build_app()
    assert demo is not None
    tab_labels = [
        comp.label
        for comp in demo.blocks.values()
        if getattr(comp, "__class__", None).__name__ == "Tab"
    ]
    assert tab_labels == ["Home", "Create dataset", "Jobs", "Settings"]


def test_crash_resume_with_stale_lock_and_edge_case_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify abrupt crash recovery (running state + dead PID lock) and ZIP edge cases."""
    import socket

    from launderlab.jobs.checkpoint import load_progress, save_progress_atomic

    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(tmp_path / "cfg_dir"))

    reg = load_model_registry()
    cpu_sys = _make_cpu_system(tmp_path)
    zpath = tmp_path / "edge_cases.zip"
    src_dir = tmp_path / "edge_src"
    src_dir.mkdir()

    # Diverse dataset: nested dirs, duplicate basenames, spaces, unicode, alpha, grayscale, EXIF, corrupt, txt
    p1 = src_dir / "dup1.png"
    _make_sample_image(128, 128, (100, 150, 200)).save(p1)
    p2 = src_dir / "dup2.png"
    _make_sample_image(128, 128, (50, 90, 140)).save(p2)
    p_alpha = src_dir / "alpha.png"
    Image.new("RGBA", (96, 88), (200, 100, 50, 128)).save(p_alpha)
    p_gray = src_dir / "gray.png"
    Image.new("L", (80, 96), 140).save(p_gray)
    p_exif = src_dir / "exif.jpg"
    im_ex = _make_sample_image(100, 80, (20, 180, 90))
    ex = im_ex.getexif()
    ex[274] = 6
    im_ex.save(p_exif, exif=ex)

    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(p1, arcname="folder one/photo.png")
        zf.write(p2, arcname="folder two/photo.png")
        zf.write(p_alpha, arcname="alpha images/with spaces 01.png")
        zf.write(p_gray, arcname="unicode/café_テスト_02.png")
        zf.write(p_exif, arcname="exif/rotated.jpg")
        zf.writestr("notes/readme.txt", b"unsupported text file")
        zf.writestr("bad/corrupt.jpg", b"\xff\xd8\xff\xe0broken")

    settings = AppSettings(
        data_root=str(tmp_path / "data_root"),
        workspace_dir=str(tmp_path / "data_root" / "jobs"),
    )
    mgr = JobManager(settings=settings, registry=reg)
    job_dir = tmp_path / "data_root" / "jobs" / "job_crash_test"
    cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(job_dir),
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.0,
        dtype="float32",
        device="cpu",
    )
    mgr.create_job(cfg, job_dir=job_dir)
    report, _ = mgr.validate_job(job_dir, system=cpu_sys)
    assert report.supported_count == 5
    assert report.skipped_count == 1
    assert report.corrupted_count == 1

    # Simulate cancelling after 2 images, then overwrite state to 'running' + stale dead PID .lock
    ctrl = JobControl()
    base_runner = VaeRunner(
        reg.get("sd15_vae"), device="cpu", dtype="float32", vae=FakeAutoencoderKL()
    )
    calls = 0

    class CrashSimRunner:
        def load(self) -> None:
            base_runner.load()

        def unload(self) -> None:
            base_runner.unload()

        def run_image(self, image, **kwargs):
            nonlocal calls
            calls += 1
            res = base_runner.run_image(image, **kwargs)
            if calls == 2:
                ctrl.request_cancel()
            return res

    mgr.run_job(job_dir, system=cpu_sys, control=ctrl, runner_override=CrashSimRunner())
    prog = load_progress(job_dir / "progress.json")
    prog.state = "running"  # Simulate abrupt crash before clean state transition
    save_progress_atomic(prog, job_dir / "progress.json")
    (job_dir / ".lock").write_text(
        json.dumps(
            {
                "resource": f"job:{prog.job_id}",
                "pid": 99999999,
                "hostname": socket.gethostname(),
                "created_at": "2020-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    # New JobManager (fresh process simulation) resumes seamlessly without duplicate work!
    mgr2 = JobManager(settings=settings, registry=reg)
    resumed_calls = 0
    resume_runner = VaeRunner(
        reg.get("sd15_vae"), device="cpu", dtype="float32", vae=FakeAutoencoderKL()
    )

    class CountingResumeRunner:
        def load(self) -> None:
            resume_runner.load()

        def unload(self) -> None:
            resume_runner.unload()

        def run_image(self, image, **kwargs):
            nonlocal resumed_calls
            resumed_calls += 1
            return resume_runner.run_image(image, **kwargs)

    prog_done, pkg = mgr2.run_job(job_dir, system=cpu_sys, runner_override=CountingResumeRunner())
    assert prog_done.state == "completed"
    assert prog_done.completed_count == 5
    assert prog_done.resumed_skipped_count == 2
    assert resumed_calls == 3
    assert pkg is not None and verify_output_zip(pkg.zip_path).verified

    manifest = load_manifest_jsonl(job_dir / "manifest.jsonl")
    rel_paths = {m.original_relative_path for m in manifest}
    assert "folder one/photo.png" in rel_paths
    assert "folder two/photo.png" in rel_paths
    assert "unicode/café_テスト_02.png" in rel_paths
    assert "alpha images/with spaces 01.png" in rel_paths
    exif_rec = next(m for m in manifest if m.original_relative_path == "exif/rotated.jpg")
    assert (exif_rec.input_width, exif_rec.input_height) == (80, 100)


def test_img2img_strength_semantics_and_s0_separation(tmp_path: Path) -> None:
    from launderlab.errors import ConfigValidationError
    from launderlab.jobs.processor import _build_runner

    reg = load_model_registry()
    gpu_sys = _make_gpu_system(tmp_path)

    # Confirm s=0 builds VaeRunner while s>0 builds Img2ImgRunner
    vae_cfg = JobConfig(
        input_zip="in.zip",
        output_dir=str(tmp_path / "j0"),
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.0,
        dtype="float16",
        device="cuda",
    )
    vae_cap = evaluate_profile_capability(reg.get("sd15_vae"), gpu_sys)
    assert isinstance(_build_runner(vae_cfg, reg.get("sd15_vae"), vae_cap), VaeRunner)

    i2i_prof = reg.get("sd15_img2img")
    i2i_cap = evaluate_profile_capability(i2i_prof, gpu_sys)
    i2i_cfg = JobConfig(
        input_zip="in.zip",
        output_dir=str(tmp_path / "j1"),
        profile="sd15_img2img",
        mode="img2img",
        strength=0.10,
        inference_steps=20,
        dtype="float16",
        device="cuda",
    )
    assert isinstance(_build_runner(i2i_cfg, i2i_prof, i2i_cap), Img2ImgRunner)

    # Direct Img2ImgRunner rejects s=0 and NaN cleanly
    guard_runner = Img2ImgRunner(i2i_prof, device="cpu", dtype="float32", pipeline=FakeImg2ImgPipeline())
    sample_img = _make_sample_image(259, 197, (110, 130, 150))
    with pytest.raises(ConfigValidationError, match="VAE encode-decode"):
        guard_runner.run_image(sample_img, strength=0.0)
    with pytest.raises(ConfigValidationError, match="finite"):
        guard_runner.run_image(sample_img, strength=float("nan"))

    zpath = tmp_path / "nonsquare.zip"
    src_p = tmp_path / "rect.png"
    sample_img.save(src_p)
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(src_p, arcname="aspect/rect.png")

    settings = AppSettings(workspace_dir=str(tmp_path / "ws"))
    mgr = JobManager(settings=settings, registry=reg)

    bands = [
        (0.05, "laundered_low"),
        (0.10, "laundered_low"),
        (0.17, "laundered_medium"),
        (0.20, "laundered_medium"),
        (0.30, "edited_stress"),
        (0.50, "edited_stress"),
    ]
    parent_ids: set[str] = set()
    for strength, expected_label in bands:
        fake_pipe = FakeImg2ImgPipeline()
        runner = Img2ImgRunner(i2i_prof, device="cpu", dtype="float32", pipeline=fake_pipe)
        jdir = tmp_path / "ws" / f"job_s_{str(strength).replace('.', '')}"
        cfg = JobConfig(
            input_zip=str(zpath),
            output_dir=str(jdir),
            profile="sd15_img2img",
            mode="img2img",
            strength=strength,
            inference_steps=20,
            scheduler="DDIMScheduler",
            seed_policy="fixed",
            job_seed=777,
            dtype="float32",
            device="cpu",
        )
        mgr.create_job(cfg, job_dir=jdir)
        mgr.validate_job(jdir, system=gpu_sys)
        prog, pkg = mgr.run_job(jdir, system=gpu_sys, runner_override=runner)
        assert prog.state == "completed"
        assert pkg is not None and verify_output_zip(pkg.zip_path).verified
        assert len(fake_pipe.calls) == 1
        call = fake_pipe.calls[0]
        assert call["prompt"] == ""
        assert call["negative_prompt"] == ""
        assert call["strength"] == pytest.approx(strength)
        assert call["steps"] == 20
        assert call["seed"] == 777
        assert call["size"] == (264, 200)

        recs = load_manifest_jsonl(jdir / "manifest.jsonl")
        assert len(recs) == 1
        rec = recs[0]
        parent_ids.add(rec.parent_id)
        assert rec.class_label == expected_label
        assert rec.mode == "img2img"
        assert rec.strength == pytest.approx(strength)
        assert rec.num_inference_steps == 20
        assert rec.scheduler == "DDIMScheduler"
        assert rec.prompt == ""
        assert rec.negative_prompt == ""
        assert rec.seed == 777
        assert rec.input_width == 259 and rec.input_height == 197
        assert rec.processed_width == 264 and rec.processed_height == 200
        assert f"__s{strength:.2f}__" in (rec.output_filename or "")

    assert len(parent_ids) == 1


def test_create_job_refuses_overwrite_and_bad_checksum_raises_job_state_error(tmp_path: Path) -> None:
    reg = load_model_registry()
    img_path = tmp_path / "src.png"
    _make_sample_image(64, 64, (20, 40, 60)).save(img_path)
    zpath = tmp_path / "input.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(img_path, arcname="src.png")

    job_dir = tmp_path / "job_existing"
    cfg = JobConfig(
        input_zip=str(zpath),
        output_dir=str(job_dir),
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.0,
        dtype="float32",
        device="cpu",
    )
    mgr = JobManager(settings=AppSettings(workspace_dir=str(tmp_path / "ws")), registry=reg)
    mgr.create_job(cfg, job_dir=job_dir)
    with pytest.raises(JobStateError, match="already contains"):
        mgr.create_job(cfg, job_dir=job_dir)

    # Malformed checksums.sha256 raises JobStateError instead of raw ValueError.
    bad_out = tmp_path / "bad_output.zip"
    with zipfile.ZipFile(bad_out, "w") as zf:
        for req in ("manifest.csv", "manifest.jsonl", "job_config.yaml", "README.txt", "logs/processing.log"):
            zf.writestr(req, "")
        zf.writestr("checksums.sha256", "not-a-valid-line-without-two-spaces\n")
    with pytest.raises(JobStateError, match="Malformed checksums.sha256"):
        verify_output_zip(bad_out)


def test_gradio_launch_security_guards_host_auth_and_allowed_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gradio as gr

    from launderlab.ui.gradio_app import launch_app

    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(tmp_path / "cfg"))

    with pytest.raises(LaunderLabError, match="insecure-lan"):
        launch_app(server_name="0.0.0.0", server_port=7869, prevent_thread_lock=True)

    with pytest.raises(LaunderLabError, match="no-auth"):
        launch_app(
            server_name="0.0.0.0",
            server_port=7869,
            allow_lan=True,
            no_auth=True,
            prevent_thread_lock=True,
        )

    captured: list[dict[str, object]] = []

    def _fake_blocks_launch(self, **kwargs):
        captured.append(kwargs)
        return (self, f"http://{kwargs['server_name']}:{kwargs['server_port']}", "")

    monkeypatch.setattr(gr.Blocks, "launch", _fake_blocks_launch)

    # Default loopback launch enables per-session auth and excludes Path.cwd() from allowed_paths.
    launch_app(server_name="127.0.0.1", server_port=7869, prevent_thread_lock=True)
    assert len(captured) == 1
    first = captured[0]
    assert first["share"] is False
    auth = first["auth"]
    assert isinstance(auth, tuple) and auth[0] == "launderlab" and len(auth[1]) >= 12
    allowed = [str(p) for p in first["allowed_paths"]]  # type: ignore[union-attr]
    assert str(Path.cwd()) not in allowed

    # Explicit --no-auth allowed on loopback only.
    launch_app(server_name="127.0.0.1", server_port=7869, no_auth=True, prevent_thread_lock=True)
    assert captured[1]["auth"] is None

    # LAN bind succeeds when both allow_lan=True and auth is active.
    launch_app(
        server_name="0.0.0.0",
        server_port=7869,
        allow_lan=True,
        auth_token="team-secret",
        prevent_thread_lock=True,
    )
    assert captured[2]["auth"] == ("launderlab", "team-secret")
