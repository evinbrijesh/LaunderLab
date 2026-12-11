"""Integration tests for offline model transfer, cross-machine readiness, and real-weight portability."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from launderlab.cli import main as cli_main
from launderlab.config import AppSettings, JobConfig, load_app_settings, save_app_settings
from launderlab.errors import ArchiveSafetyError, SetupError
from launderlab.hardware.capability import evaluate_profile_capability
from launderlab.hardware.detector import (
    SystemCapabilities,
    detect_system_capabilities,
    inspect_model_cache_for_profile,
)
from launderlab.jobs.manager import JobManager
from launderlab.models.registry import ModelProfile, load_model_registry
from launderlab.packaging.output_zip import verify_output_zip
from launderlab.setup.offline_bundle import (
    export_model_bundle,
    import_model_bundle,
    verify_cached_models,
)
from launderlab.setup.setup_state import SetupState, save_setup_state
from launderlab.startup_service import run_startup_checks
from launderlab.storage.model_cache import (
    ModelCacheRecord,
    load_model_cache_state,
    save_model_cache_state,
)
from launderlab.storage.paths import ensure_storage_dirs, resolve_storage_paths
from launderlab.ui.gradio_app import build_app


def _mock_system(
    tmp_path: Path,
    *,
    cuda_available: bool = True,
    gpu_name: str | None = "NVIDIA GeForce RTX 5050 Laptop GPU",
    vram_total_gb: float | None = 8.0,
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
        gpu_compute_capability="sm_120" if cuda_available else None,
        gpu_arch_list=["sm_120"] if cuda_available else [],
        cuda_kernel_compatible=cuda_available,
        vram_total_gb=vram_total_gb if cuda_available else None,
        vram_free_gb=(vram_total_gb - 0.4) if cuda_available and vram_total_gb else None,
        vram_source="mock" if cuda_available else None,
        ram_total_gb=16.0,
        ram_available_gb=12.0,
        cpu_count=8,
        workspace_path=str(tmp_path / "jobs"),
        workspace_writable=True,
        disk_total_gb=200.0,
        disk_free_gb=100.0,
        packages=pkgs,
    )


def _populate_snapshot(
    profile: ModelProfile,
    cache_dir: Path,
    *,
    revision: str = "a" * 40,
    include_safety_checker: bool = False,
) -> Path:
    repo_id = profile.vae_id if profile.component == "vae" else profile.model_id
    repo_dir = cache_dir / f"models--{repo_id.replace('/', '--')}"
    snap_dir = repo_dir / "snapshots" / revision
    refs_dir = repo_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text(revision, encoding="utf-8")

    if profile.component == "vae":
        (snap_dir / "config.json").write_text('{"_class_name": "AutoencoderKL"}', encoding="utf-8")
        (snap_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"fake-safetensors-weights")
    else:
        idx: dict[str, Any] = {
            "_class_name": "StableDiffusionImg2ImgPipeline",
            "vae": ["diffusers", "AutoencoderKL"],
            "unet": ["diffusers", "UNet2DConditionModel"],
            "scheduler": ["diffusers", "PNDMScheduler"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
        }
        if profile.id == "sdxl_img2img":
            idx["text_encoder_2"] = ["transformers", "CLIPTextModelWithProjection"]
            idx["tokenizer_2"] = ["transformers", "CLIPTokenizer"]
        (snap_dir / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
        for sub in ("vae", "unet", "text_encoder"):
            (snap_dir / sub).mkdir(parents=True, exist_ok=True)
            (snap_dir / sub / "config.json").write_text("{}", encoding="utf-8")
        (snap_dir / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"fake-vae")
        (snap_dir / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(b"fake-unet")
        (snap_dir / "text_encoder" / "model.safetensors").write_bytes(b"fake-te")
        (snap_dir / "scheduler").mkdir(parents=True, exist_ok=True)
        (snap_dir / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
        (snap_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
        (snap_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
        if profile.id == "sdxl_img2img":
            for sub2 in ("text_encoder_2", "tokenizer_2"):
                (snap_dir / sub2).mkdir(parents=True, exist_ok=True)
            (snap_dir / "text_encoder_2" / "config.json").write_text("{}", encoding="utf-8")
            (snap_dir / "text_encoder_2" / "model.safetensors").write_bytes(b"fake-te2")
            (snap_dir / "tokenizer_2" / "vocab.json").write_text("{}", encoding="utf-8")
        if include_safety_checker:
            (snap_dir / "safety_checker").mkdir(parents=True, exist_ok=True)
            (snap_dir / "safety_checker" / "model.safetensors").write_bytes(b"unused-safety")
    return snap_dir


def _mark_validated(
    profile: ModelProfile,
    snap_dir: Path,
    state_path: Path,
    *,
    validated: bool = True,
    gpu_name: str = "NVIDIA GeForce RTX 5050 Laptop GPU",
    pytorch_version: str = "2.10.0",
) -> None:
    records = load_model_cache_state(state_path)
    records[profile.id] = ModelCacheRecord(
        profile=profile.id,
        model_id=profile.model_id,
        vae_id=profile.vae_id,
        local_path=str(snap_dir),
        revision=snap_dir.name,
        downloaded=True,
        cached=True,
        loadable=True,
        runtime_validated=validated,
        disk_usage_bytes=sum(p.stat().st_size for p in snap_dir.rglob("*") if p.is_file()),
        approx_download_size_gb=profile.approx_download_size_gb,
        validated_on_gpu=gpu_name if validated else None,
        validated_pytorch_version=pytorch_version if validated else None,
        notes="Runtime-validated" if validated else "Pending validation",
    )
    save_model_cache_state(records, state_path)


class _DummyOfflineRunner:
    def __init__(self, profile: ModelProfile, device: str, dtype: str, load_only: bool) -> None:
        self.profile = profile
        self.device = device
        self.dtype = dtype
        self.load_only = load_only

    def load(self) -> None:
        assert os.environ.get("HF_HUB_OFFLINE") == "1"

    def run_synthetic_dry_run(self) -> float:
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        return 1.25

    def run_image(self, image: Any, **_kwargs: Any) -> tuple[Any, dict[str, Any]]:
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        return image, {"latency_s": 0.01}

    def unload(self) -> None:
        return None


def test_offline_cli_transfer_and_doctor_with_mock_runners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reg = load_model_registry()
    src_data = tmp_path / "source_data"
    src_cache = tmp_path / "source_cache"
    src_paths = resolve_storage_paths(data_root=src_data, model_cache_dir=src_cache)
    ensure_storage_dirs(src_paths)
    sys_8gb = _mock_system(tmp_path, cuda_available=True, vram_total_gb=8.0)

    for pid in ("sd15_vae", "sd15_img2img"):
        prof = reg.get(pid)
        snap = _populate_snapshot(prof, src_paths.model_cache_dir, include_safety_checker=True)
        _mark_validated(prof, snap, src_paths.model_state_path, validated=True)

    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(src_data))
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(src_cache))
    monkeypatch.setattr("launderlab.setup.offline_bundle.detect_system_capabilities", lambda **_kw: sys_8gb)

    ext = "tar.zst" if shutil.which("zstd") else "tar.gz"
    bundle_file = tmp_path / "usb_drive" / f"launderlab_models_sd15.{ext}"

    assert (
        cli_main(
            [
                "models",
                "export",
                "--profiles",
                "sd15_vae,sd15_img2img",
                "--output",
                str(bundle_file),
                "--yes",
                "--json",
            ]
        )
        == 0
    )
    export_payload = json.loads(capsys.readouterr().out)
    assert Path(export_payload["archive_path"]).is_file()

    # Delete source cache to prove target import depends exclusively on the bundle archive.
    shutil.rmtree(src_cache)
    dst_data = tmp_path / "target_data"
    dst_cache = tmp_path / "target_cache"
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(dst_data))
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(dst_cache))

    assert cli_main(["models", "verify", "--input", str(bundle_file), "--json"]) == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["verified"] is True
    assert ver_payload["included_profiles"] == ["sd15_vae", "sd15_img2img"]

    # Import completely offline (simulating --offline with local mock runner validating HF_HUB_OFFLINE=1).
    imp_res = import_model_bundle(
        bundle_file,
        data_root=dst_data,
        model_cache_dir=dst_cache,
        run_dry_run=True,
        system=sys_8gb,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert imp_res.offline_enforced
    assert len(imp_res.results) == 2
    assert all(r.final_status == "Ready" for r in imp_res.results)

    # Offline cache verification with mock runner succeeds without network access.
    ver_cached = verify_cached_models(
        data_root=dst_data,
        model_cache_dir=dst_cache,
        run_dry_run=True,
        system=sys_8gb,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert ver_cached.verified and ver_cached.destination_cache_dir == str(dst_cache.resolve())

    # CLI models verify on synthetic dummy bytes reports clean local load failure without attempting online fetch.
    assert cli_main(["models", "verify", "--no-dry-run", "--json"]) == 2
    cache_ver_payload = json.loads(capsys.readouterr().out)
    assert cache_ver_payload["destination_cache_dir"] == str(dst_cache.resolve())
    assert len(cache_ver_payload["errors"]) == 3

    # CLI `--no-dry-run` on offline import also preserves loadable=True & runtime_validated=False cleanly.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "nodry_data"))
        mp.setenv("LAUNDERLAB_MODEL_CACHE", str(tmp_path / "nodry_cache"))
        imp_nodry = import_model_bundle(
            bundle_file,
            run_dry_run=False,
            system=sys_8gb,
            runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
        )
        assert all(r.loadable and not r.runtime_validated and r.dry_run_skipped for r in imp_nodry.results)
        assert all(r.final_status == "Loadable (dry-run skipped)" for r in imp_nodry.results)

    assert cli_main(["doctor", "--json"]) == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["paths"]["data_root"] == str(dst_data.resolve())
    assert doc_payload["paths"]["model_cache_dir"] == str(dst_cache.resolve())
    assert doc_payload["paths"]["outputs_dir"] == str((dst_data / "outputs").resolve())

    # Ensure Gradio UI builds cleanly against imported offline model cache state.
    app = build_app()
    assert app is not None


def test_cross_machine_vram_recalculation_marks_valid_files_blocked_on_4gb_gpu(tmp_path: Path) -> None:
    reg = load_model_registry()
    src_paths = resolve_storage_paths(data_root=tmp_path / "src_12gb", model_cache_dir=tmp_path / "cache_12gb")
    ensure_storage_dirs(src_paths)
    sys_12gb = _mock_system(tmp_path, cuda_available=True, gpu_name="NVIDIA RTX 3060 12GB", vram_total_gb=12.0)

    sdxl = reg.get("sdxl_img2img")
    snap = _populate_snapshot(sdxl, src_paths.model_cache_dir)
    _mark_validated(sdxl, snap, src_paths.model_state_path, validated=True, gpu_name="NVIDIA RTX 3060 12GB")

    bundle = tmp_path / "sdxl_bundle.tar.gz"
    export_model_bundle(
        ["sdxl_img2img"],
        bundle,
        data_root=src_paths.data_root,
        model_cache_dir=src_paths.model_cache_dir,
        auto_confirm=True,
        system=sys_12gb,
    )

    # Target machine: simulated 4 GB RTX 3050 laptop.
    sys_4gb = _mock_system(tmp_path, cuda_available=True, gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU", vram_total_gb=4.0)
    dst_paths = resolve_storage_paths(data_root=tmp_path / "dst_4gb", model_cache_dir=tmp_path / "cache_4gb")
    imp = import_model_bundle(
        bundle,
        data_root=dst_paths.data_root,
        model_cache_dir=dst_paths.model_cache_dir,
        system=sys_4gb,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    res = imp.results[0]
    assert res.files_verified is True
    assert res.downloaded is True
    assert res.cached is True
    assert res.loadable is True
    assert res.hardware_compatible is False
    assert res.hardware_status == "blocked"
    assert res.runtime_validated is False
    assert res.final_status == "Blocked on this device"

    # CPU-only cache verification also keeps files verified while reporting blocked img2img status.
    sys_cpu = _mock_system(tmp_path, cuda_available=False, gpu_name=None, vram_total_gb=None)
    cpu_ver = verify_cached_models(
        profile_ids=["sdxl_img2img"],
        data_root=dst_paths.data_root,
        model_cache_dir=dst_paths.model_cache_dir,
        system=sys_cpu,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert cpu_ver.verified is True
    assert cpu_ver.results[0].final_status == "Blocked on this device"


def test_cache_dir_and_env_var_resolve_identically_across_cli_ui_import_and_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reg = load_model_registry()
    vae_prof = reg.get("sd15_vae")
    sys_8gb = _mock_system(tmp_path, cuda_available=True, vram_total_gb=8.0)

    cfg_dir = tmp_path / "cfg_dir"
    data_dir = tmp_path / "data_root"
    stale_cache = tmp_path / "stale_cache"
    env_cache = tmp_path / "env_override_cache"
    cli_cache = tmp_path / "explicit_cli_cache"

    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(data_dir))
    monkeypatch.delenv("LAUNDERLAB_MODEL_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    # Persist stale settings.yaml and setup.json paths first to ensure overrides win everywhere.
    save_app_settings(AppSettings(data_root=str(data_dir), model_cache_dir=str(stale_cache)))
    save_setup_state(
        SetupState(
            setup_version=1,
            completed=True,
            data_root=str(data_dir),
            model_cache_dir=str(stale_cache),
        ),
        data_dir / "setup.json",
    )

    # Build a small valid bundle once.
    src_paths = resolve_storage_paths(data_root=tmp_path / "src_data", model_cache_dir=tmp_path / "src_cache")
    ensure_storage_dirs(src_paths)
    snap = _populate_snapshot(vae_prof, src_paths.model_cache_dir)
    _mark_validated(vae_prof, snap, src_paths.model_state_path, validated=True)
    bundle = tmp_path / "portable_sd15.tar.gz"
    export_model_bundle(
        ["sd15_vae"],
        bundle,
        data_root=src_paths.data_root,
        model_cache_dir=src_paths.model_cache_dir,
        auto_confirm=True,
        system=sys_8gb,
    )

    # 1. LAUNDERLAB_MODEL_CACHE overrides saved settings/setup across UI, doctor, list, import, and verify.
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(env_cache))
    assert resolve_storage_paths().model_cache_dir == env_cache.resolve()
    assert load_app_settings().model_cache_dir == str(env_cache.resolve())
    assert run_startup_checks(registry=reg).paths.model_cache_dir == env_cache.resolve()
    assert cli_main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["paths"]["model_cache_dir"] == str(env_cache.resolve())
    assert cli_main(["models", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["model_cache_dir"] == str(env_cache.resolve())

    imp_env = import_model_bundle(
        bundle,
        system=sys_8gb,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert imp_env.destination_cache_dir == str(env_cache.resolve())
    ver_env = verify_cached_models(
        profile_ids=["sd15_vae"],
        system=sys_8gb,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert ver_env.destination_cache_dir == str(env_cache.resolve())

    # 2. Explicit --cache-dir overrides even LAUNDERLAB_MODEL_CACHE consistently.
    assert run_startup_checks(registry=reg, model_cache_dir=cli_cache).paths.model_cache_dir == cli_cache.resolve()
    assert cli_main(["doctor", "--cache-dir", str(cli_cache), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["paths"]["model_cache_dir"] == str(cli_cache.resolve())
    assert cli_main(["models", "list", "--cache-dir", str(cli_cache), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["model_cache_dir"] == str(cli_cache.resolve())

    imp_cli = import_model_bundle(
        bundle,
        model_cache_dir=cli_cache,
        system=sys_8gb,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert imp_cli.destination_cache_dir == str(cli_cache.resolve())
    ver_cli = verify_cached_models(
        profile_ids=["sd15_vae"],
        model_cache_dir=cli_cache,
        system=sys_8gb,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert ver_cli.destination_cache_dir == str(cli_cache.resolve())


@pytest.mark.skipif(
    os.environ.get("LAUNDERLAB_RUN_MODEL_TESTS") != "1",
    reason="Set LAUNDERLAB_RUN_MODEL_TESTS=1 to run real RTX 5050 offline export/import/processing test.",
)
def test_real_rtx5050_offline_sd15_export_import_and_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real end-to-end portability test using cached SD 1.5 VAE & img2img weights without network access."""
    reg = load_model_registry()
    host_system = detect_system_capabilities(workspace_dir=tmp_path, registry=reg)
    vae_entry = inspect_model_cache_for_profile(reg.get("sd15_vae"))
    i2i_entry = inspect_model_cache_for_profile(reg.get("sd15_img2img"))
    if not (vae_entry.cached and i2i_entry.cached and host_system.cuda_available):
        pytest.skip("Requires cached sd15_vae, cached sd15_img2img, and CUDA GPU on host.")

    # Point isolated source metadata directly at host cache read-only to avoid duplicating 4.6 GB on /tmp before export.
    assert vae_entry.snapshot_path is not None and i2i_entry.snapshot_path is not None
    host_cache_dir = Path(vae_entry.snapshot_path).parent.parent.parent
    src_data = tmp_path / "src_real_data"
    src_paths = resolve_storage_paths(data_root=src_data, model_cache_dir=host_cache_dir)
    ensure_storage_dirs(src_paths)

    src_records: dict[str, ModelCacheRecord] = {}
    for pid, host_entry in (("sd15_vae", vae_entry), ("sd15_img2img", i2i_entry)):
        prof = reg.get(pid)
        assert host_entry.snapshot_path is not None
        host_snap = Path(host_entry.snapshot_path)
        src_records[pid] = ModelCacheRecord(
            profile=pid,
            model_id=prof.model_id,
            vae_id=prof.vae_id,
            local_path=str(host_snap),
            revision=host_snap.name,
            downloaded=True,
            cached=True,
            loadable=True,
            runtime_validated=True,
            disk_usage_bytes=sum(p.stat().st_size for p in host_snap.rglob("*") if p.is_file()),
            approx_download_size_gb=prof.approx_download_size_gb,
            validated_on_gpu=host_system.gpu_name,
            validated_pytorch_version=host_system.pytorch_version,
            notes="Validated real host weights",
        )
    save_model_cache_state(src_records, src_paths.model_state_path)

    ext = "tar.zst" if shutil.which("zstd") else "tar.gz"
    bundle_path = tmp_path / f"real_sd15_bundle.{ext}"
    exp_res = export_model_bundle(
        ["sd15_vae", "sd15_img2img"],
        bundle_path,
        data_root=src_data,
        model_cache_dir=host_cache_dir,
        require_validated=True,
        auto_confirm=True,
    )
    assert Path(exp_res.archive_path).is_file()

    dst_data = tmp_path / "offline_machine_data"
    dst_cache = tmp_path / "offline_machine_cache"
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(dst_data))
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(dst_cache))
    monkeypatch.setenv("HF_HOME", str(dst_cache.parent))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("DIFFUSERS_OFFLINE", "1")
    # Unreachable loopback endpoint guarantees any accidental network call fails loudly.
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")

    imp_res = import_model_bundle(
        bundle_path,
        data_root=dst_data,
        model_cache_dir=dst_cache,
        conflict_policy="ask",
        run_dry_run=True,
    )
    # Remove temporary export archive immediately after import so /tmp keeps generous headroom for job outputs.
    bundle_path.unlink(missing_ok=True)
    Path(exp_res.sidecar_sha256_path).unlink(missing_ok=True)
    assert imp_res.offline_enforced
    assert all(r.files_verified and r.loadable and r.runtime_validated and r.final_status == "Ready" for r in imp_res.results)

    # Process a real test image completely offline for both s=0 VAE and s=0.10 img2img and verify output ZIPs.
    img = Image.new("RGB", (256, 256), (210, 220, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 236, 236], outline=(35, 75, 165), width=4)
    draw.ellipse([70, 70, 186, 186], fill=(195, 85, 65))
    img_path = tmp_path / "sample.png"
    img.save(img_path)
    zpath = tmp_path / "sample.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(img_path, arcname="sample.png")

    offline_sys = detect_system_capabilities(workspace_dir=dst_data / "jobs", registry=reg, hub_cache_dir=dst_cache)
    mgr = JobManager(registry=reg)
    for pid, mode, strength in (("sd15_vae", "vae_encode_decode", 0.0), ("sd15_img2img", "img2img", 0.10)):
        prof = reg.get(pid)
        cap = evaluate_profile_capability(prof, offline_sys)
        jdir = dst_data / "jobs" / f"offline_{pid}"
        cfg = JobConfig(
            input_zip=str(zpath),
            output_dir=str(jdir),
            profile=pid,
            mode=mode,
            strength=strength,
            inference_steps=20,
            dtype=cap.recommended_dtype,
            device=cap.recommended_device,
        )
        mgr.create_job(cfg, job_dir=jdir)
        mgr.validate_job(jdir, system=offline_sys)
        prog, pkg = mgr.run_job(jdir, system=offline_sys, capability=cap)
        assert prog.state == "completed"
        assert pkg is not None and verify_output_zip(pkg.zip_path).verified


def test_offline_bundle_blocks_pickle_bin_by_default_and_supports_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_sys = _mock_system(tmp_path)
    monkeypatch.setattr("launderlab.setup.offline_bundle.detect_system_capabilities", lambda **kw: mock_sys)

    reg = load_model_registry()
    prof = reg.get("sd15_vae")
    assert prof.pinned_revision is not None

    src_data = tmp_path / "src_data"
    src_cache = tmp_path / "src_cache"
    paths = resolve_storage_paths(data_root=src_data, model_cache_dir=src_cache)
    ensure_storage_dirs(paths)

    repo_dir = src_cache / f"models--{prof.vae_id.replace('/', '--')}"
    rev = "b" * 40
    snap_dir = repo_dir / "snapshots" / rev
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "refs" / "main").write_text(rev, encoding="utf-8")
    (snap_dir / "config.json").write_text('{"_class_name": "AutoencoderKL"}', encoding="utf-8")
    (snap_dir / "diffusion_pytorch_model.bin").write_bytes(b"pickle-weights-payload")

    _mark_validated(prof, snap_dir, paths.model_state_path, validated=True)

    bundle_tar = tmp_path / "legacy_bin_bundle.tar.gz"
    with pytest.raises((SetupError, ArchiveSafetyError)):
        export_model_bundle(
            ["sd15_vae"],
            bundle_tar,
            data_root=src_data,
            model_cache_dir=src_cache,
            auto_confirm=True,
            allow_pickle_weights=False,
        )

    exp = export_model_bundle(
        ["sd15_vae"],
        bundle_tar,
        data_root=src_data,
        model_cache_dir=src_cache,
        auto_confirm=True,
        allow_pickle_weights=True,
    )
    assert Path(exp.archive_path).is_file()

    dst_data = tmp_path / "dst_data"
    dst_cache = tmp_path / "dst_cache"

    with pytest.raises(ArchiveSafetyError, match="safetensors|pickle"):
        import_model_bundle(
            bundle_tar,
            data_root=dst_data,
            model_cache_dir=dst_cache,
            system=mock_sys,
            runner_factory=lambda p, d, dt, lo: _DummyOfflineRunner(p, d, dt, lo),
            allow_pickle_weights=False,
        )

    imp = import_model_bundle(
        bundle_tar,
        data_root=dst_data,
        model_cache_dir=dst_cache,
        run_dry_run=True,
        system=mock_sys,
        runner_factory=lambda p, d, dt, lo: _DummyOfflineRunner(p, d, dt, lo),
        allow_pickle_weights=True,
    )
    assert imp.results[0].final_status == "Ready"
