"""Unit and persistence tests for storage paths, locks, setup wizard, bundles, and reset."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from launderlab.cli import main as cli_main
from launderlab.errors import ConfigValidationError, ResourceLockedError, SetupError
from launderlab.hardware.capability import evaluate_all_profiles
from launderlab.hardware.detector import SystemCapabilities, inspect_model_cache_for_profile
from launderlab.models.registry import load_model_registry
from launderlab.setup.downloader import (
    _allow_patterns_for_profile,
    download_profile_weights,
    verify_required_model_files,
)
from launderlab.setup.first_run import execute_setup_wizard
from launderlab.setup.setup_state import hardware_signature_changed, load_setup_state
from launderlab.setup.wizard import recommend_model_bundle
from launderlab.storage.cleanup import cleanup_tmp_dir, reset_application_data
from launderlab.storage.locks import ResourceLock
from launderlab.storage.model_cache import refresh_model_cache_records
from launderlab.storage.paths import ensure_storage_dirs, resolve_storage_paths
from launderlab.storage.persistent_state import scan_startup_state


def _fake_system(
    tmp_path: Path,
    *,
    cuda_available: bool,
    gpu_name: str | None = "Mock GPU",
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
        vram_free_gb=(vram_total_gb - 0.3) if cuda_available and vram_total_gb else None,
        vram_source="mock" if cuda_available else None,
        ram_total_gb=16.0,
        ram_available_gb=12.0,
        cpu_count=8,
        workspace_path=str(tmp_path / "jobs"),
        workspace_writable=True,
        disk_total_gb=200.0,
        disk_free_gb=100.0,
        packages=pkgs,
        image_library_support={"PNG": True},
        model_cache={},
    )


def _populate_fake_vae_cache(cache_dir: Path, repo_id: str) -> Path:
    snap = cache_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "rev123"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text('{"scaling_factor": 0.18215}', encoding="utf-8")
    (snap / "diffusion_pytorch_model.safetensors").write_bytes(b"fake-weights")
    return snap


def test_persistent_storage_paths_and_startup_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(tmp_path / "cfg_dir"))
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(tmp_path / "hf_cache"))

    paths = resolve_storage_paths()
    ensure_storage_dirs(paths)
    assert paths.data_root == (tmp_path / "data_root").resolve()
    assert paths.jobs_dir.is_dir()
    assert paths.models_dir.is_dir()
    assert paths.outputs_dir.is_dir()
    assert paths.tmp_dir.is_dir()

    scan = scan_startup_state(paths)
    assert scan.needs_first_run_setup is True
    assert scan.unfinished_jobs == []


def test_bundle_recommendations_for_hardware_tiers(tmp_path: Path) -> None:
    reg = load_model_registry()

    cpu_sys = _fake_system(tmp_path, cuda_available=False)
    cpu_caps = evaluate_all_profiles(cpu_sys, registry=reg)
    b_cpu = recommend_model_bundle(cpu_sys, cpu_caps, {}, registry=reg)
    assert b_cpu.recommended_profiles == ["sd15_vae"]
    assert "sd15_img2img" in b_cpu.blocked_profiles

    gpu_4gb = _fake_system(tmp_path, cuda_available=True, gpu_name="RTX 3050 4GB", vram_total_gb=4.0)
    caps_4 = evaluate_all_profiles(gpu_4gb, registry=reg)
    b_4 = recommend_model_bundle(gpu_4gb, caps_4, {}, registry=reg)
    assert b_4.recommended_profiles == ["sd15_vae", "sd15_pipeline_vae", "sd15_img2img"]
    assert "sdxl_img2img" in b_4.blocked_profiles

    gpu_6gb = _fake_system(tmp_path, cuda_available=True, gpu_name="RTX 3050 6GB", vram_total_gb=6.0)
    caps_6 = evaluate_all_profiles(gpu_6gb, registry=reg)
    b_6 = recommend_model_bundle(gpu_6gb, caps_6, {}, registry=reg)
    assert set(b_6.recommended_profiles) == {"sd15_vae", "sd15_pipeline_vae", "sd15_img2img", "sd21_vae"}
    assert "sdxl_img2img" in b_6.blocked_profiles

    gpu_8gb = _fake_system(tmp_path, cuda_available=True, gpu_name="RTX 5050 8GB", vram_total_gb=8.0)
    caps_8 = evaluate_all_profiles(gpu_8gb, registry=reg)
    b_8 = recommend_model_bundle(gpu_8gb, caps_8, {}, registry=reg)
    assert set(["sd15_vae", "sd15_img2img", "sd21_vae", "sd21_img2img", "sdxl_vae"]).issubset(
        b_8.recommended_profiles
    )
    assert "sdxl_img2img" in b_8.optional_profiles


def test_resource_lock_active_and_stale_recovery(tmp_path: Path) -> None:
    lock_path = tmp_path / "job_001" / ".lock"
    with ResourceLock(lock_path, resource="job_001"):
        assert lock_path.is_file()
        # Same running PID triggers active lock error
        with pytest.raises(ResourceLockedError, match="Another LaunderLab process"):
            ResourceLock(lock_path, resource="job_001").acquire()
        with pytest.raises(ResourceLockedError, match="Refusing to delete active lock"):
            ResourceLock.recover_stale_lock(lock_path)
    assert not lock_path.exists()

    # Simulate crashed PID lock
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    import socket

    lock_path.write_text(
        json.dumps(
            {
                "resource": "job_001",
                "pid": 99999999,
                "hostname": socket.gethostname(),
                "created_at": "2020-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ResourceLockedError, match="stale lock"):
        ResourceLock(lock_path, resource="job_001").acquire()
    assert ResourceLock.recover_stale_lock(lock_path) is True
    assert not lock_path.exists()


def test_setup_wizard_download_validation_persistence_and_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "persistent_data"
    cache_dir = tmp_path / "persistent_cache"
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(data_root))
    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(cache_dir))

    reg = load_model_registry()

    def _fake_snapshot_download(**kwargs):
        return str(_populate_fake_vae_cache(Path(kwargs["cache_dir"]), kwargs["repo_id"]))

    class _MockRunner:
        def load(self) -> None:
            pass

        def run_image(self, image, **_kwargs):
            return image

        def unload(self) -> None:
            pass

    # Execute setup wizard for sd15_vae
    res = execute_setup_wizard(
        bundle_choice="custom",
        custom_profiles=["sd15_vae"],
        data_root=data_root,
        model_cache_dir=cache_dir,
        accept_licenses=True,
        run_downloads=True,
        run_validation=True,
        registry=reg,
        snapshot_download_fn=_fake_snapshot_download,
        runner_factory=lambda *_: _MockRunner(),
    )
    assert res.setup_state.completed is True
    assert "sd15_vae" in res.setup_state.downloaded_profiles
    assert "sd15_vae" in res.setup_state.validated_profiles

    # Re-scan startup state -> setup skipped, model shows Runtime-validated!
    paths = resolve_storage_paths(data_root=data_root, model_cache_dir=cache_dir)
    scan = scan_startup_state(paths, registry=reg)
    assert scan.needs_first_run_setup is False
    assert scan.model_records["sd15_vae"].downloaded is True
    assert scan.model_records["sd15_vae"].cached is True
    assert scan.model_records["sd15_vae"].loadable is True
    assert scan.model_records["sd15_vae"].runtime_validated is True

    # Hardware signature change detection
    prev = load_setup_state(paths.setup_json_path)
    assert prev is not None
    changed_sys = _fake_system(tmp_path, cuda_available=True, gpu_name="Different GPU", vram_total_gb=4.0)
    changed, reasons = hardware_signature_changed(prev, changed_sys)
    assert changed is True
    assert len(reasons) >= 1

    # Refreshes invalidate validation when GPU changed
    refreshed = refresh_model_cache_records(
        state_path=paths.model_state_path,
        model_cache_dir=paths.model_cache_dir,
        system=changed_sys,
        registry=reg,
    )
    assert refreshed["sd15_vae"].cached is True
    assert refreshed["sd15_vae"].runtime_validated is False

    # Cleanup tmp dir
    stale_tmp = paths.tmp_dir / "old_dir"
    stale_tmp.mkdir(parents=True, exist_ok=True)
    os.utime(stale_tmp, (0, 0))
    assert cleanup_tmp_dir(paths, retention_hours=1) == 1

    # Destructive reset requires exact DELETE
    with pytest.raises(ConfigValidationError, match="DELETE"):
        reset_application_data(paths, confirmation_text="yes")

    reset_res = reset_application_data(paths, confirmation_text="DELETE", delete_models=True)
    assert reset_res["reset_completed"] is True
    assert not paths.setup_json_path.exists()
    assert scan_startup_state(paths, registry=reg).needs_first_run_setup is True


def test_download_verification_and_licence_check(tmp_path: Path) -> None:
    reg = load_model_registry()
    prof_21 = reg.get("sd21_vae")

    with pytest.raises(SetupError, match="licence"):
        execute_setup_wizard(
            bundle_choice="custom",
            custom_profiles=["sd21_vae"],
            data_root=tmp_path / "d",
            model_cache_dir=tmp_path / "c",
            accept_licenses=False,
            run_downloads=True,
            run_validation=False,
            registry=reg,
        )

    # Incomplete download fails required file verification
    bad_snap = tmp_path / "bad_snap"
    bad_snap.mkdir()
    ok, missing = verify_required_model_files(prof_21, bad_snap)
    assert ok is False
    assert missing

    with pytest.raises(SetupError, match="missing"):
        download_profile_weights(
            prof_21,
            model_cache_dir=tmp_path / "c2",
            models_dir=tmp_path / "m2",
            snapshot_download_fn=lambda **_k: str(bad_snap),
        )


def test_cli_setup_skip_and_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "cli_data"))
    monkeypatch.setenv("LAUNDERLAB_CONFIG_DIR", str(tmp_path / "cli_cfg"))
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(tmp_path / "cli_cache"))

    assert cli_main(["setup", "--bundle", "skip", "--json"]) == 0
    setup_out = json.loads(capsys.readouterr().out)
    assert setup_out["setup_state"]["completed"] is True
    assert setup_out["setup_state"]["skipped_downloads"] is True

    assert cli_main(["reset", "--confirm", "DELETE", "--json"]) == 0
    reset_out = json.loads(capsys.readouterr().out)
    assert reset_out["reset_completed"] is True


def test_partial_img2img_cache_requires_weights_and_allow_patterns(tmp_path: Path) -> None:
    reg = load_model_registry()
    prof = reg.get("sd21_img2img")

    patterns = _allow_patterns_for_profile(prof)
    assert patterns is not None
    assert "feature_extractor/*" in patterns

    hub_dir = tmp_path / "hub"
    snap = hub_dir / "models--sd2-community--stable-diffusion-2-1-base" / "snapshots" / "abc123"
    (snap / "unet").mkdir(parents=True)
    (snap / "vae").mkdir(parents=True)
    (snap / "model_index.json").write_text("{}", encoding="utf-8")
    (snap / "unet" / "config.json").write_text("{}", encoding="utf-8")
    (snap / "vae" / "config.json").write_text("{}", encoding="utf-8")

    # Configs alone must not count as cached when weights are absent.
    partial = inspect_model_cache_for_profile(prof, hub_cache_dir=hub_dir)
    assert partial.cached is False

    (snap / "scheduler").mkdir(parents=True)
    (snap / "text_encoder").mkdir(parents=True)
    (snap / "tokenizer").mkdir(parents=True)
    (snap / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
    (snap / "text_encoder" / "config.json").write_text("{}", encoding="utf-8")
    (snap / "text_encoder" / "model.safetensors").write_bytes(b"te")
    (snap / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (snap / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(b"unet")
    (snap / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"vae")
    complete = inspect_model_cache_for_profile(prof, hub_cache_dir=hub_dir)
    assert complete.cached is True
