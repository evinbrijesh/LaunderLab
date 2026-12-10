"""Unit tests for configuration, model registry, and strength validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from launderlab.config import (
    AppSettings,
    JobConfig,
    PostprocessConfig,
    classify_strength_band,
    load_app_settings,
    load_job_config,
    save_app_settings,
    save_job_config,
)
from launderlab.errors import ConfigValidationError
from launderlab.models.registry import load_model_registry


def test_registry_contains_all_required_profiles() -> None:
    registry = load_model_registry()
    expected = {
        "sd15_vae",
        "sd21_vae",
        "sdxl_vae",
        "sd15_img2img",
        "sd21_img2img",
        "sdxl_img2img",
    }
    ids = {p.id for p in registry.list_profiles()}
    assert expected.issubset(ids)

    sd15_vae = registry.get("sd15_vae")
    assert sd15_vae.mode == "vae_encode_decode"
    assert sd15_vae.component == "vae"
    assert sd15_vae.model_id == "stabilityai/sd-vae-ft-mse"
    assert sd15_vae.size_multiple == 8


def test_unknown_profile_raises() -> None:
    registry = load_model_registry()
    with pytest.raises(ConfigValidationError, match="Unknown model profile"):
        registry.get("nonexistent_profile")


def test_classify_strength_band_semantics() -> None:
    assert classify_strength_band("vae_encode_decode", 0.0) == "laundered_s0"
    assert classify_strength_band("img2img", 0.05) == "laundered_low"
    assert classify_strength_band("img2img", 0.10) == "laundered_low"
    assert classify_strength_band("img2img", 0.15) == "laundered_medium"
    assert classify_strength_band("img2img", 0.20) == "laundered_medium"
    assert classify_strength_band("img2img", 0.30) == "edited_stress"
    assert classify_strength_band("img2img", 0.50) == "edited_stress"
    assert classify_strength_band("img2img", 0.75) == "high_strength"


def test_vae_mode_rejects_nonzero_strength() -> None:
    cfg = JobConfig(
        input_zip="a.zip",
        output_dir="runs/j1",
        profile="sd15_vae",
        mode="vae_encode_decode",
        strength=0.10,
    )
    with pytest.raises(ConfigValidationError, match="exact strength"):
        cfg.validate()


def test_img2img_mode_rejects_zero_strength_with_actionable_error() -> None:
    cfg = JobConfig(
        input_zip="a.zip",
        output_dir="runs/j1",
        profile="sd15_img2img",
        mode="img2img",
        strength=0.0,
    )
    with pytest.raises(ConfigValidationError, match="VAE encode-decode mode"):
        cfg.validate()


def test_img2img_rejects_too_few_steps_for_low_strength() -> None:
    cfg = JobConfig(
        input_zip="a.zip",
        output_dir="runs/j1",
        profile="sd15_img2img",
        mode="img2img",
        strength=0.05,
        inference_steps=10,
    )
    with pytest.raises(ConfigValidationError, match="effective denoising steps would be 0"):
        cfg.validate()


def test_default_job_yaml_loads_and_validates() -> None:
    cfg = load_job_config(Path("configs/default_job.yaml"))
    assert cfg.profile == "sd15_vae"
    assert cfg.mode == "vae_encode_decode"
    assert cfg.strength == 0.0
    assert cfg.seed_policy == "derived"


def test_save_and_reload_job_config_and_settings(tmp_path: Path) -> None:
    cfg = JobConfig(
        input_zip="in.zip",
        output_dir="out",
        profile="sd15_img2img",
        mode="img2img",
        strength=0.10,
        inference_steps=20,
        scheduler="DDIMScheduler",
        postprocess=PostprocessConfig(enabled=True, resize_scale=0.5, jpeg_quality=80),
    )
    cfg_path = save_job_config(cfg, tmp_path / "job.yaml")
    reloaded = load_job_config(cfg_path)
    assert reloaded.strength == 0.10
    assert reloaded.postprocess.enabled is True
    assert reloaded.postprocess.jpeg_quality == 80

    settings = AppSettings(
        data_root=str(tmp_path / "data"),
        model_cache_dir=str(tmp_path / "cache"),
        workspace_dir=str(tmp_path / "ws"),
        default_port=7899,
    )
    spath = save_app_settings(settings, tmp_path / "settings.yaml")
    loaded_settings = load_app_settings(spath)
    assert loaded_settings.default_port == 7899
    assert loaded_settings.data_root == str(tmp_path / "data")
