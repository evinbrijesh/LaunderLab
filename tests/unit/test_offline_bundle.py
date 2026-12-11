"""Unit and archive-security tests for offline model bundle export, import, and verification."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from launderlab.cli import main as cli_main
from launderlab.errors import (
    ArchiveSafetyError,
    ConfigValidationError,
    InsufficientDiskSpaceError,
    ResourceLockedError,
    SetupError,
)
from launderlab.hardware.detector import SystemCapabilities
from launderlab.models.registry import ModelProfile, load_model_registry
from launderlab.setup.downloader import collect_required_profile_files, verify_required_model_files
from launderlab.setup.offline_bundle import (
    export_model_bundle,
    import_model_bundle,
    offline_hf_environment,
    plan_model_export,
    verify_model_bundle,
)
from launderlab.storage.locks import ResourceLock
from launderlab.storage.model_cache import (
    ModelCacheRecord,
    load_model_cache_state,
    save_model_cache_state,
)
from launderlab.storage.paths import ensure_storage_dirs, resolve_storage_paths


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
    complete: bool = True,
    include_safety_checker: bool = False,
    weight_payload: bytes = b"fake-safetensors-weights-v1",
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
        if complete:
            (snap_dir / "diffusion_pytorch_model.safetensors").write_bytes(weight_payload)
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
        (snap_dir / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(weight_payload + b"-vae")
        (snap_dir / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(weight_payload + b"-unet")
        if complete:
            (snap_dir / "text_encoder" / "model.safetensors").write_bytes(weight_payload + b"-te")
            (snap_dir / "scheduler").mkdir(parents=True, exist_ok=True)
            (snap_dir / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
            (snap_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
            (snap_dir / "tokenizer" / "vocab.json").write_text("{}", encoding="utf-8")
            if profile.id == "sdxl_img2img":
                for sub2 in ("text_encoder_2", "tokenizer_2"):
                    (snap_dir / sub2).mkdir(parents=True, exist_ok=True)
                (snap_dir / "text_encoder_2" / "config.json").write_text("{}", encoding="utf-8")
                (snap_dir / "text_encoder_2" / "model.safetensors").write_bytes(weight_payload + b"-te2")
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
    loaded_offline_env: list[tuple[str, str | None]] = []

    def __init__(self, profile: ModelProfile, device: str, dtype: str, load_only: bool) -> None:
        self.profile = profile
        self.device = device
        self.dtype = dtype
        self.load_only = load_only

    def load(self) -> None:
        self.loaded_offline_env.append((self.profile.id, os.environ.get("HF_HUB_OFFLINE")))

    def run_synthetic_dry_run(self) -> float:
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        return 1.25

    def run_image(self, image: Any, **_kwargs: Any) -> tuple[Any, dict[str, Any]]:
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        return image, {"latency_s": 0.01}

    def unload(self) -> None:
        return None


def test_required_files_for_vae_and_img2img_exclude_safety_checker(tmp_path: Path) -> None:
    reg = load_model_registry()
    vae_snap = _populate_snapshot(reg.get("sd15_vae"), tmp_path / "cache")
    vae_ok, vae_missing = verify_required_model_files(reg.get("sd15_vae"), vae_snap)
    assert vae_ok and not vae_missing
    vae_rels = {p.relative_to(vae_snap).as_posix() for p in collect_required_profile_files(reg.get("sd15_vae"), vae_snap)}
    assert vae_rels == {"config.json", "diffusion_pytorch_model.safetensors"}

    i2i_snap = _populate_snapshot(reg.get("sd15_img2img"), tmp_path / "cache", include_safety_checker=True)
    i2i_ok, i2i_missing = verify_required_model_files(reg.get("sd15_img2img"), i2i_snap)
    assert i2i_ok and not i2i_missing
    i2i_rels = {
        p.relative_to(i2i_snap).as_posix()
        for p in collect_required_profile_files(reg.get("sd15_img2img"), i2i_snap)
    }
    assert "safety_checker/model.safetensors" not in i2i_rels
    assert {
        "model_index.json",
        "vae/diffusion_pytorch_model.safetensors",
        "unet/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors",
        "scheduler/scheduler_config.json",
        "tokenizer/vocab.json",
    }.issubset(i2i_rels)

    incomplete = _populate_snapshot(reg.get("sd15_img2img"), tmp_path / "inc", complete=False)
    inc_ok, inc_missing = verify_required_model_files(reg.get("sd15_img2img"), incomplete)
    assert not inc_ok
    assert any("text_encoder" in m or "scheduler" in m for m in inc_missing)


def test_export_rejects_unvalidated_unknown_and_declined_confirmation(tmp_path: Path) -> None:
    reg = load_model_registry()
    paths = resolve_storage_paths(data_root=tmp_path / "src_data", model_cache_dir=tmp_path / "src_cache")
    ensure_storage_dirs(paths)
    sys_info = _mock_system(tmp_path)

    with pytest.raises(ConfigValidationError):
        plan_model_export(
            ["nonexistent_profile"],
            tmp_path / "bad.tar.gz",
            data_root=paths.data_root,
            model_cache_dir=paths.model_cache_dir,
            system=sys_info,
        )

    vae_prof = reg.get("sd15_vae")
    snap = _populate_snapshot(vae_prof, paths.model_cache_dir)
    _mark_validated(vae_prof, snap, paths.model_state_path, validated=False)

    with pytest.raises(SetupError, match="runtime-validated"):
        plan_model_export(
            ["sd15_vae"],
            tmp_path / "unval.tar.gz",
            data_root=paths.data_root,
            model_cache_dir=paths.model_cache_dir,
            require_validated=True,
            system=sys_info,
        )

    _mark_validated(vae_prof, snap, paths.model_state_path, validated=True)
    with pytest.raises(SetupError, match="cancelled"):
        export_model_bundle(
            ["sd15_vae"],
            tmp_path / "declined.tar.gz",
            data_root=paths.data_root,
            model_cache_dir=paths.model_cache_dir,
            confirm_callback=lambda _plan: False,
            system=sys_info,
        )


def test_bundle_export_manifest_checksums_and_targz_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = load_model_registry()
    src_paths = resolve_storage_paths(data_root=tmp_path / "src_data", model_cache_dir=tmp_path / "src_cache")
    ensure_storage_dirs(src_paths)
    sys_info = _mock_system(tmp_path)

    for pid in ("sd15_vae", "sd15_img2img"):
        prof = reg.get(pid)
        snap = _populate_snapshot(prof, src_paths.model_cache_dir, include_safety_checker=True)
        _mark_validated(prof, snap, src_paths.model_state_path, validated=True)

    # Extra unrelated dirs must never enter bundle.
    (src_paths.jobs_dir / "job_secret").mkdir(parents=True, exist_ok=True)
    (src_paths.jobs_dir / "job_secret" / "private.png").write_bytes(b"user-image")

    bundle_path = tmp_path / "usb_transfer" / "launderlab_models_sd15.tar.gz"
    res = export_model_bundle(
        ["sd15_vae", "sd15_img2img"],
        bundle_path,
        data_root=src_paths.data_root,
        model_cache_dir=src_paths.model_cache_dir,
        auto_confirm=True,
        system=sys_info,
    )
    assert res.archive_format == "tar.gz"
    assert Path(res.sidecar_sha256_path).is_file()
    assert res.manifest.bundle_format_version == 1
    assert res.manifest.created_by == "LaunderLab"
    assert [p.profile_id for p in res.manifest.profiles] == ["sd15_vae", "sd15_img2img"]
    assert all(p.model_sha256 and p.file_count > 0 for p in res.manifest.profiles)

    with tarfile.open(bundle_path, "r:gz") as tf:
        names = tf.getnames()
        assert any(n.endswith("bundle.json") for n in names)
        assert any(n.endswith("checksums.sha256") for n in names)
        assert any(n.endswith("README.txt") for n in names)
        assert not any("job_secret" in n or "safety_checker" in n for n in names)

    # Target machine using LAUNDERLAB_MODEL_CACHE override (never hardcoded ~/local/launderlab).
    dst_cache = tmp_path / "custom_offline_cache"
    monkeypatch.setenv("LAUNDERLAB_DATA_ROOT", str(tmp_path / "dst_data"))
    monkeypatch.setenv("LAUNDERLAB_MODEL_CACHE", str(dst_cache))
    resolved_dst = resolve_storage_paths()
    assert resolved_dst.model_cache_dir == dst_cache.resolve()

    _DummyOfflineRunner.loaded_offline_env.clear()
    ver = verify_model_bundle(bundle_path, system=sys_info)
    assert ver.verified and ver.included_profiles == ["sd15_vae", "sd15_img2img"]

    imp = import_model_bundle(
        bundle_path,
        system=sys_info,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert imp.offline_enforced
    assert imp.destination_cache_dir == str(dst_cache.resolve())
    assert [r.final_status for r in imp.results] == ["Ready", "Ready"]
    assert all(env == "1" for _pid, env in _DummyOfflineRunner.loaded_offline_env)
    assert "HF_HUB_OFFLINE" not in os.environ

    records = load_model_cache_state(resolved_dst.model_state_path)
    assert records["sd15_vae"].runtime_validated
    assert records["sd15_img2img"].runtime_validated


@pytest.mark.parametrize(
    ("tamper_mode", "expected_exc"),
    [
        ("traversal", ArchiveSafetyError),
        ("absolute", ArchiveSafetyError),
        ("symlink", ArchiveSafetyError),
        ("hardlink", ArchiveSafetyError),
        ("disallowed_ext", ArchiveSafetyError),
        ("duplicate_member", ArchiveSafetyError),
        ("checksum_mismatch", ArchiveSafetyError),
        ("bad_version", SetupError),
        ("missing_file", ArchiveSafetyError),
        ("unknown_profile", ConfigValidationError),
    ],
)
def test_untrusted_bundle_rejection_preserves_cache_and_cleans_staging(
    tmp_path: Path,
    tamper_mode: str,
    expected_exc: type[Exception],
) -> None:
    reg = load_model_registry()
    src_paths = resolve_storage_paths(data_root=tmp_path / "src_data", model_cache_dir=tmp_path / "src_cache")
    ensure_storage_dirs(src_paths)
    sys_info = _mock_system(tmp_path)

    vae_prof = reg.get("sd15_vae")
    snap = _populate_snapshot(vae_prof, src_paths.model_cache_dir)
    _mark_validated(vae_prof, snap, src_paths.model_state_path, validated=True)

    clean_bundle = tmp_path / "clean.tar.gz"
    export_model_bundle(
        ["sd15_vae"],
        clean_bundle,
        data_root=src_paths.data_root,
        model_cache_dir=src_paths.model_cache_dir,
        auto_confirm=True,
        system=sys_info,
    )

    tampered_bundle = tmp_path / f"tampered_{tamper_mode}.tar.gz"
    resigned_manifest: bytes | None = None
    with tarfile.open(clean_bundle, "r:gz") as src_tf:
        members = [(m, src_tf.extractfile(m).read() if m.isfile() else b"") for m in src_tf.getmembers()]

    if tamper_mode == "unknown_profile":
        rewritten: list[tuple[str, bytes]] = []
        sha_lines: list[str] = []
        for member, raw in members:
            name = member.name
            if name.endswith("bundle.json"):
                parsed = json.loads(raw.decode("utf-8"))
                parsed["profiles"][0]["profile_id"] = "mystery_model_999"
                raw = json.dumps(parsed).encode("utf-8")
                resigned_manifest = raw
            rewritten.append((name, raw))
        for name, raw in rewritten:
            if not name.endswith("checksums.sha256"):
                sha_lines.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
        checksum_bytes = ("\n".join(sha_lines) + "\n").encode("utf-8")
        with tarfile.open(tampered_bundle, "w:gz") as dst_tf:
            for name, raw in rewritten:
                payload = checksum_bytes if name.endswith("checksums.sha256") else raw
                info = tarfile.TarInfo(name=name)
                info.size = len(payload)
                dst_tf.addfile(info, io.BytesIO(payload))
    else:
        with tarfile.open(tampered_bundle, "w:gz") as dst_tf:
            for member, raw in members:
                if tamper_mode == "missing_file" and member.name.endswith("diffusion_pytorch_model.safetensors"):
                    continue
                if tamper_mode == "checksum_mismatch" and member.name.endswith("diffusion_pytorch_model.safetensors"):
                    raw = b"CORRUPTED-WEIGHTS"
                if tamper_mode == "bad_version" and member.name.endswith("bundle.json"):
                    parsed = json.loads(raw.decode("utf-8"))
                    parsed["bundle_format_version"] = 99
                    raw = json.dumps(parsed).encode("utf-8")

                info = tarfile.TarInfo(name=member.name)
                info.size = len(raw)
                dst_tf.addfile(info, io.BytesIO(raw))

                if tamper_mode == "duplicate_member" and member.name.endswith("README.txt"):
                    dup = tarfile.TarInfo(name=member.name)
                    dup.size = len(raw)
                    dst_tf.addfile(dup, io.BytesIO(raw))

            if tamper_mode == "traversal":
                ti = tarfile.TarInfo("launderlab_models_bundle/models/sd15_vae/../../escape.txt")
                ti.size = 4
                dst_tf.addfile(ti, io.BytesIO(b"oops"))
            elif tamper_mode == "absolute":
                ti = tarfile.TarInfo("/tmp/absolute_escape.txt")
                ti.size = 4
                dst_tf.addfile(ti, io.BytesIO(b"oops"))
            elif tamper_mode == "symlink":
                ti = tarfile.TarInfo("launderlab_models_bundle/models/sd15_vae/sym.json")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "/etc/passwd"
                dst_tf.addfile(ti)
            elif tamper_mode == "hardlink":
                ti = tarfile.TarInfo("launderlab_models_bundle/models/sd15_vae/hard.json")
                ti.type = tarfile.LNKTYPE
                ti.linkname = "launderlab_models_bundle/bundle.json"
                dst_tf.addfile(ti)
            elif tamper_mode == "disallowed_ext":
                evil = b"import os\n"
                ti = tarfile.TarInfo("launderlab_models_bundle/models/sd15_vae/exploit.py")
                ti.size = len(evil)
                dst_tf.addfile(ti, io.BytesIO(evil))
    _ = resigned_manifest

    # Pre-populate sentinel in target cache to prove existing cache is untouched on failure.
    dst_paths = resolve_storage_paths(data_root=tmp_path / "dst_data", model_cache_dir=tmp_path / "dst_cache")
    ensure_storage_dirs(dst_paths)
    sentinel = dst_paths.model_cache_dir / "sentinel.txt"
    sentinel.write_text("keep-me", encoding="utf-8")

    with pytest.raises(expected_exc):
        import_model_bundle(
            tampered_bundle,
            data_root=dst_paths.data_root,
            model_cache_dir=dst_paths.model_cache_dir,
            system=sys_info,
            runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
        )

    assert sentinel.read_text(encoding="utf-8") == "keep-me"
    assert list(dst_paths.tmp_dir.iterdir()) == []


def test_offline_env_enforced_and_corrupted_tar_rejected(tmp_path: Path) -> None:
    assert "HF_HUB_OFFLINE" not in os.environ
    with offline_hf_environment():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        assert os.environ["DIFFUSERS_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in os.environ

    corrupt = tmp_path / "corrupt.tar.zst"
    corrupt.write_bytes(b"not-a-valid-tar-zst-archive")
    dst_paths = resolve_storage_paths(data_root=tmp_path / "dst_data", model_cache_dir=tmp_path / "dst_cache")
    with pytest.raises(ArchiveSafetyError):
        import_model_bundle(
            corrupt,
            data_root=dst_paths.data_root,
            model_cache_dir=dst_paths.model_cache_dir,
            system=_mock_system(tmp_path),
        )


def test_replacement_policies_for_same_and_differing_revisions(tmp_path: Path) -> None:
    reg = load_model_registry()
    vae_prof = reg.get("sd15_vae")
    sys_info = _mock_system(tmp_path)
    rev1 = "1" * 40
    rev2 = "2" * 40

    def _make_bundle(rev: str, payload: bytes, name: str) -> Path:
        sp = resolve_storage_paths(data_root=tmp_path / f"src_{name}", model_cache_dir=tmp_path / f"cache_{name}")
        ensure_storage_dirs(sp)
        snap = _populate_snapshot(vae_prof, sp.model_cache_dir, revision=rev, weight_payload=payload)
        _mark_validated(vae_prof, snap, sp.model_state_path, validated=True)
        out = tmp_path / f"{name}.tar.gz"
        export_model_bundle(
            ["sd15_vae"],
            out,
            data_root=sp.data_root,
            model_cache_dir=sp.model_cache_dir,
            auto_confirm=True,
            system=sys_info,
        )
        return out

    bundle_r1 = _make_bundle(rev1, b"weights-rev1", "b1")
    bundle_r2 = _make_bundle(rev2, b"weights-rev2", "b2")

    dst_paths = resolve_storage_paths(data_root=tmp_path / "dst_data", model_cache_dir=tmp_path / "dst_cache")
    factory = lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo)  # noqa: E731

    first = import_model_bundle(
        bundle_r1,
        data_root=dst_paths.data_root,
        model_cache_dir=dst_paths.model_cache_dir,
        system=sys_info,
        runner_factory=factory,
    )
    assert first.results[0].revision == rev1

    # Same revision with policy='ask' keeps & verifies automatically with warning.
    same = import_model_bundle(
        bundle_r1,
        data_root=dst_paths.data_root,
        model_cache_dir=dst_paths.model_cache_dir,
        conflict_policy="ask",
        system=sys_info,
        runner_factory=factory,
    )
    assert same.results[0].action_taken == "kept_existing"
    assert same.warnings

    # Differing revision without explicit resolution fails safely without overwriting.
    with pytest.raises(SetupError, match="different revision"):
        import_model_bundle(
            bundle_r2,
            data_root=dst_paths.data_root,
            model_cache_dir=dst_paths.model_cache_dir,
            conflict_policy="ask",
            system=sys_info,
            runner_factory=factory,
        )

    # conflict_policy='cancel' cancels safely.
    with pytest.raises(SetupError, match="cancelled"):
        import_model_bundle(
            bundle_r2,
            data_root=dst_paths.data_root,
            model_cache_dir=dst_paths.model_cache_dir,
            conflict_policy="cancel",
            system=sys_info,
            runner_factory=factory,
        )

    # conflict_policy='alongside' installs rev2 alongside rev1 and keeps rev1 on disk.
    along = import_model_bundle(
        bundle_r2,
        data_root=dst_paths.data_root,
        model_cache_dir=dst_paths.model_cache_dir,
        conflict_policy="alongside",
        system=sys_info,
        runner_factory=factory,
    )
    assert along.results[0].action_taken == "installed_alongside"
    assert along.results[0].revision == rev2
    repo_root = dst_paths.model_cache_dir / f"models--{vae_prof.vae_id.replace('/', '--')}"
    assert (repo_root / "snapshots" / rev1).is_dir()
    assert (repo_root / "snapshots" / rev2).is_dir()

    # conflict_policy='replace' with r1 replaces active snapshot cleanly.
    rep = import_model_bundle(
        bundle_r1,
        data_root=dst_paths.data_root,
        model_cache_dir=dst_paths.model_cache_dir,
        conflict_policy="replace",
        system=sys_info,
        runner_factory=factory,
    )
    assert rep.results[0].action_taken == "replaced"
    assert rep.results[0].revision == rev1
    assert not (repo_root / "snapshots" / rev2).exists()


def test_lock_and_disk_space_guards_and_tar_zst_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = load_model_registry()
    vae_prof = reg.get("sd15_vae")
    sys_info = _mock_system(tmp_path)

    src_paths = resolve_storage_paths(data_root=tmp_path / "src_data", model_cache_dir=tmp_path / "src_cache")
    ensure_storage_dirs(src_paths)
    snap = _populate_snapshot(vae_prof, src_paths.model_cache_dir)
    _mark_validated(vae_prof, snap, src_paths.model_state_path, validated=True)

    # Insufficient disk space during export.
    orig_disk_usage = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=100, used=99, free=1))
    with pytest.raises(InsufficientDiskSpaceError):
        export_model_bundle(
            ["sd15_vae"],
            tmp_path / "no_space.tar.gz",
            data_root=src_paths.data_root,
            model_cache_dir=src_paths.model_cache_dir,
            auto_confirm=True,
            system=sys_info,
        )
    monkeypatch.setattr(shutil, "disk_usage", orig_disk_usage)

    # Export .tar.zst when zstd is available (otherwise skip cleanly).
    if shutil.which("zstd") is None:
        zst_bundle = tmp_path / "bundle.tar.gz"
    else:
        zst_bundle = tmp_path / "bundle.tar.zst"

    res = export_model_bundle(
        ["sd15_vae"],
        zst_bundle,
        data_root=src_paths.data_root,
        model_cache_dir=src_paths.model_cache_dir,
        auto_confirm=True,
        system=sys_info,
    )
    assert Path(res.archive_path).is_file()

    # Insufficient disk space on import.
    dst_paths = resolve_storage_paths(data_root=tmp_path / "dst_data", model_cache_dir=tmp_path / "dst_cache")
    ensure_storage_dirs(dst_paths)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(total=100, used=99, free=1))
    with pytest.raises(InsufficientDiskSpaceError):
        import_model_bundle(
            zst_bundle,
            data_root=dst_paths.data_root,
            model_cache_dir=dst_paths.model_cache_dir,
            system=sys_info,
        )
    monkeypatch.setattr(shutil, "disk_usage", orig_disk_usage)

    # Active ResourceLock blocks concurrent import cleanly.
    with (
        ResourceLock(dst_paths.models_dir / ".download.lock", resource="offline_model_import"),
        pytest.raises(ResourceLockedError),
    ):
        import_model_bundle(
            zst_bundle,
            data_root=dst_paths.data_root,
            model_cache_dir=dst_paths.model_cache_dir,
            system=sys_info,
        )

    # Also check CLI help for new models subcommands succeeds cleanly.
    assert cli_main(["models", "list", "--workspace", str(tmp_path / "src_data"), "--json"]) == 0


def test_targz_fallback_without_zstd_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reg = load_model_registry()
    vae_prof = reg.get("sd15_vae")
    sys_info = _mock_system(tmp_path)
    src_data = tmp_path / "src_data"
    src_cache = tmp_path / "src_cache"
    src_paths = resolve_storage_paths(data_root=src_data, model_cache_dir=src_cache)
    ensure_storage_dirs(src_paths)
    snap = _populate_snapshot(vae_prof, src_paths.model_cache_dir)
    _mark_validated(vae_prof, snap, src_paths.model_state_path, validated=True)

    orig_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda cmd: None if cmd == "zstd" else orig_which(cmd))
    monkeypatch.setattr("launderlab.setup.offline_bundle._has_python_zstandard", lambda: False)
    monkeypatch.setattr("launderlab.setup.offline_bundle.detect_system_capabilities", lambda **_kw: sys_info)

    requested_out = tmp_path / "portable_bundle.tar.zst"
    assert (
        cli_main(
            [
                "models",
                "export",
                "--profiles",
                "sd15_vae",
                "--output",
                str(requested_out),
                "--data-root",
                str(src_data),
                "--cache-dir",
                str(src_cache),
                "--yes",
                "--json",
            ]
        )
        == 0
    )
    exp_json = json.loads(capsys.readouterr().out)
    fallback_path = Path(exp_json["archive_path"])
    assert exp_json["archive_format"] == "tar.gz"
    assert fallback_path.name == "portable_bundle.tar.gz"
    assert fallback_path.is_file()
    assert any("zstd" in w.lower() for w in exp_json["warnings"])

    assert cli_main(["models", "verify", "--input", str(fallback_path), "--json"]) == 0
    ver_json = json.loads(capsys.readouterr().out)
    assert ver_json["verified"] is True

    imp = import_model_bundle(
        fallback_path,
        data_root=tmp_path / "dst_data",
        model_cache_dir=tmp_path / "dst_cache",
        system=sys_info,
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert imp.results[0].final_status == "Ready"


def test_offline_import_never_downloads_and_failed_import_preserves_existing_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub

    def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network download was attempted during --offline model operation!")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _forbid_network)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _forbid_network)

    reg = load_model_registry()
    vae_prof = reg.get("sd15_vae")
    sys_info = _mock_system(tmp_path)

    # Pre-install and validate rev1 in destination cache.
    rev1 = "1" * 40
    dst_data = tmp_path / "dst_data"
    dst_cache = tmp_path / "dst_cache"
    dst_paths = resolve_storage_paths(data_root=dst_data, model_cache_dir=dst_cache)
    ensure_storage_dirs(dst_paths)
    existing_snap = _populate_snapshot(vae_prof, dst_cache, revision=rev1, weight_payload=b"trusted-rev1-weights")
    _mark_validated(vae_prof, existing_snap, dst_paths.model_state_path, validated=True)

    weight_file = existing_snap / "diffusion_pytorch_model.safetensors"
    orig_bytes = weight_file.read_bytes()
    orig_ref = (existing_snap.parent.parent / "refs" / "main").read_text(encoding="utf-8")
    orig_state = dst_paths.model_state_path.read_text(encoding="utf-8")

    # Export a clean rev2 bundle, then corrupt its weight payload so import fails verification.
    rev2 = "2" * 40
    src_paths = resolve_storage_paths(data_root=tmp_path / "src_data", model_cache_dir=tmp_path / "src_cache")
    ensure_storage_dirs(src_paths)
    src_snap = _populate_snapshot(vae_prof, src_paths.model_cache_dir, revision=rev2, weight_payload=b"rev2-weights")
    _mark_validated(vae_prof, src_snap, src_paths.model_state_path, validated=True)
    clean_b2 = tmp_path / "b2.tar.gz"
    export_model_bundle(
        ["sd15_vae"],
        clean_b2,
        data_root=src_paths.data_root,
        model_cache_dir=src_paths.model_cache_dir,
        auto_confirm=True,
        system=sys_info,
    )
    bad_b2 = tmp_path / "bad_b2.tar.gz"
    with tarfile.open(clean_b2, "r:gz") as stf, tarfile.open(bad_b2, "w:gz") as dtf:
        for m in stf.getmembers():
            raw = stf.extractfile(m).read() if m.isfile() else b""
            if m.name.endswith("diffusion_pytorch_model.safetensors"):
                raw = b"TAMPERED-IN-TRANSIT"
            ti = tarfile.TarInfo(name=m.name)
            ti.size = len(raw)
            dtf.addfile(ti, io.BytesIO(raw))

    # Even with --offline and --replace --yes, tampered import must fail and leave rev1 untouched.
    rc = cli_main(
        [
            "models",
            "import",
            "--input",
            str(bad_b2),
            "--offline",
            "--data-root",
            str(dst_data),
            "--cache-dir",
            str(dst_cache),
            "--replace",
            "--yes",
            "--json",
        ]
    )
    assert rc == 1
    assert weight_file.read_bytes() == orig_bytes
    assert (existing_snap.parent.parent / "refs" / "main").read_text(encoding="utf-8") == orig_ref
    assert dst_paths.model_state_path.read_text(encoding="utf-8") == orig_state
    assert list(dst_paths.tmp_dir.iterdir()) == []


def test_export_never_includes_datasets_jobs_outputs_venv_or_unrelated_hf_entries(tmp_path: Path) -> None:
    reg = load_model_registry()
    vae_prof = reg.get("sd15_vae")
    sys_info = _mock_system(tmp_path)

    data_root = tmp_path / "data"
    cache_dir = tmp_path / "hf_cache"
    paths = resolve_storage_paths(data_root=data_root, model_cache_dir=cache_dir)
    ensure_storage_dirs(paths)
    snap = _populate_snapshot(vae_prof, cache_dir, include_safety_checker=True)
    _mark_validated(vae_prof, snap, paths.model_state_path, validated=True)

    # Plant forbidden workspace/dataset/venv/unrelated HF entries around and inside snapshot.
    (paths.jobs_dir / "job_001" / "outputs").mkdir(parents=True, exist_ok=True)
    (paths.jobs_dir / "job_001" / "outputs" / "secret_img.png").write_bytes(b"img")
    (paths.outputs_dir / "laundered_dataset.zip").write_bytes(b"zip")
    (data_root / "datasets").mkdir(parents=True, exist_ok=True)
    (data_root / "datasets" / "private.zip").write_bytes(b"dataset")
    (tmp_path / ".venv" / "bin").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    unrelated = cache_dir / "models--unrelated--diffusion" / "snapshots" / ("9" * 40)
    unrelated.mkdir(parents=True, exist_ok=True)
    (unrelated / "huge.safetensors").write_bytes(b"unrelated")
    (cache_dir / ".locks").mkdir(parents=True, exist_ok=True)
    (cache_dir / ".locks" / "lock.txt").write_text("x", encoding="utf-8")
    (snap / "user_dataset.zip").write_bytes(b"leak")
    (snap / "notes.txt").write_text("unrelated-note", encoding="utf-8")
    (snap / "flax_model.msgpack").write_bytes(b"flax")

    out = tmp_path / "clean_export.tar.gz"
    export_model_bundle(
        ["sd15_vae"],
        out,
        data_root=data_root,
        model_cache_dir=cache_dir,
        auto_confirm=True,
        system=sys_info,
    )
    with tarfile.open(out, "r:gz") as tf:
        members = set(tf.getnames())

    expected = {
        "README.txt",
        "bundle.json",
        "checksums.sha256",
        "models/sd15_vae/config.json",
        "models/sd15_vae/diffusion_pytorch_model.safetensors",
    }
    assert members == expected


def test_atomic_replace_retries_transient_permission_error_and_shared_vae_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from launderlab.storage.model_cache import delete_cached_model
    from launderlab.storage.paths import atomic_replace

    src = tmp_path / "src.tmp"
    dst = tmp_path / "dst.json"
    src.write_text('{"ok": true}', encoding="utf-8")

    attempts = {"count": 0}
    orig_replace = os.replace

    def _flaky_replace(a: str, b: str) -> None:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise PermissionError("Simulated Windows Defender transient lock")
        orig_replace(a, b)

    monkeypatch.setattr(os, "replace", _flaky_replace)
    monkeypatch.setattr("launderlab.storage.paths.time.sleep", lambda _s: None)
    atomic_replace(src, dst, retries=4, initial_delay_s=0.001)
    assert attempts["count"] == 3
    assert dst.read_text(encoding="utf-8") == '{"ok": true}'

    # Exhausting retries must raise cleanly.
    src2 = tmp_path / "src2.tmp"
    src2.write_text("x", encoding="utf-8")
    monkeypatch.setattr(os, "replace", lambda _a, _b: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError):
        atomic_replace(src2, dst, retries=2, initial_delay_s=0.001)
    monkeypatch.setattr(os, "replace", orig_replace)

    # Deleting sd15_pipeline_vae must not wipe sd15_img2img's shared unet/text_encoder repo.
    reg = load_model_registry()
    pipe_vae = reg.get("sd15_pipeline_vae")
    i2i = reg.get("sd15_img2img")
    paths = resolve_storage_paths(data_root=tmp_path / "d", model_cache_dir=tmp_path / "c")
    ensure_storage_dirs(paths)
    i2i_snap = _populate_snapshot(i2i, paths.model_cache_dir)
    _mark_validated(i2i, i2i_snap, paths.model_state_path, validated=True)

    removed, msg = delete_cached_model(
        pipe_vae,
        model_cache_dir=paths.model_cache_dir,
        state_path=paths.model_state_path,
        models_dir=paths.models_dir,
    )
    assert removed is False
    assert "shares cached files" in msg
    assert (i2i_snap / "unet" / "diffusion_pytorch_model.safetensors").is_file()

    # Exporting sd15_pipeline_vae packages ONLY vae/ weights, not unet/.
    vae_bundle = tmp_path / "pipe_vae_only.tar.gz"
    _mark_validated(pipe_vae, i2i_snap, paths.model_state_path, validated=True)
    export_model_bundle(
        ["sd15_pipeline_vae"],
        vae_bundle,
        data_root=paths.data_root,
        model_cache_dir=paths.model_cache_dir,
        auto_confirm=True,
        system=_mock_system(tmp_path),
    )
    with tarfile.open(vae_bundle, "r:gz") as tf:
        names = set(tf.getnames())
    assert "models/sd15_pipeline_vae/vae/diffusion_pytorch_model.safetensors" in names
    assert not any("unet" in n for n in names)

    # Replacing sd15_pipeline_vae into an existing sd15_img2img snapshot preserves unet/.
    imp = import_model_bundle(
        vae_bundle,
        data_root=paths.data_root,
        model_cache_dir=paths.model_cache_dir,
        conflict_policy="replace",
        system=_mock_system(tmp_path),
        runner_factory=lambda prof, dev, dt, lo: _DummyOfflineRunner(prof, dev, dt, lo),
    )
    assert imp.results[0].final_status == "Ready"
    assert (i2i_snap / "unet" / "diffusion_pytorch_model.safetensors").is_file()
