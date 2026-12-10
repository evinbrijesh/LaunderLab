"""Streaming dataset job processor with cancellation, failure isolation, and resume."""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from launderlab import __version__
from launderlab.config import JobConfig, classify_strength_band
from launderlab.dataset.image_io import (
    compute_sha256_file,
    load_and_normalize_image,
    save_image_atomic,
)
from launderlab.dataset.lineage import (
    build_variant_tag,
    derive_sample_seed,
    format_output_filename,
)
from launderlab.dataset.manifest import (
    ManifestRecord,
    load_manifest_jsonl,
    utc_now_iso,
    write_manifest_atomic,
)
from launderlab.dataset.postprocess import apply_postprocessing
from launderlab.dataset.validator import InputImageRecord
from launderlab.errors import (
    HardwareBlockedError,
    ImageValidationError,
    OutOfMemoryError,
)
from launderlab.hardware.capability import CapabilityResult, evaluate_profile_capability
from launderlab.hardware.detector import SystemCapabilities, detect_system_capabilities
from launderlab.jobs.checkpoint import (
    save_progress_atomic,
    verify_completed_sample,
)
from launderlab.jobs.state import JobProgress
from launderlab.metrics.difference import generate_difference_map
from launderlab.metrics.quality import compute_quality_metrics
from launderlab.models.img2img_runner import Img2ImgRunner
from launderlab.models.registry import ModelProfile
from launderlab.models.vae_runner import VaeRunner
from launderlab.storage.locks import ResourceLock


class JobControl:
    """Thread-safe pause and cancel flags checked between images."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def request_pause(self) -> None:
        self.pause_event.set()

    def clear(self) -> None:
        self.cancel_event.clear()
        self.pause_event.clear()


@dataclass(frozen=True)
class ProgressEvent:
    """Typed progress notification emitted during dataset processing."""

    job_id: str
    state: str
    total: int
    completed: int
    failed: int
    skipped_resume: int
    current_sample_id: str | None
    current_filename: str | None
    throughput_img_per_s: float
    eta_seconds: float | None
    message: str


def _resolve_runtime_options(
    config: JobConfig,
    profile: ModelProfile,
    capability: CapabilityResult,
) -> tuple[str, str, bool, bool, bool]:
    """Resolve effective device, dtype, CPU offload, VAE slicing, attention slicing."""
    if capability.is_blocked and not config.allow_risky_override:
        raise HardwareBlockedError(capability.reason)

    device = capability.recommended_device if config.device == "auto" else config.device
    if device == "cuda" and capability.recommended_device == "cpu" and not config.allow_risky_override:
        raise HardwareBlockedError(capability.reason)

    dtype = capability.recommended_dtype if config.dtype == "auto" else config.dtype
    if device == "cpu" and dtype == "float16":
        dtype = "float32"

    use_offload = (
        config.enable_cpu_offload
        if config.enable_cpu_offload is not None
        else capability.use_cpu_offload
    )
    use_vae_slicing = config.enable_vae_slicing and profile.supports_vae_slicing
    use_attn_slicing = config.enable_attention_slicing and profile.supports_attention_slicing
    return device, dtype, use_offload, use_vae_slicing, use_attn_slicing


def _build_runner(
    config: JobConfig,
    profile: ModelProfile,
    capability: CapabilityResult,
    cache_dir: str | Path | None = None,
) -> VaeRunner | Img2ImgRunner:
    device, dtype, use_offload, use_vae_slicing, use_attn_slicing = _resolve_runtime_options(
        config, profile, capability
    )
    if config.mode == "vae_encode_decode":
        return VaeRunner(
            profile=profile,
            device=device,
            dtype=dtype,
            revision=config.checkpoint_revision,
            cache_dir=cache_dir,
            enable_vae_slicing=use_vae_slicing,
        )
    return Img2ImgRunner(
        profile=profile,
        device=device,
        dtype=dtype,
        revision=config.checkpoint_revision,
        cache_dir=cache_dir,
        enable_cpu_offload=use_offload,
        enable_vae_slicing=use_vae_slicing,
        enable_attention_slicing=use_attn_slicing,
    )


def process_dataset_job(
    *,
    job_dir: Path,
    config: JobConfig,
    profile: ModelProfile,
    input_records: list[InputImageRecord],
    progress: JobProgress,
    logger: logging.Logger,
    system: SystemCapabilities | None = None,
    capability: CapabilityResult | None = None,
    control: JobControl | None = None,
    runner_override: Any | None = None,
    progress_callback: Callable[[ProgressEvent], None] | None = None,
    retry_failed_only: bool = False,
    model_cache_dir: str | Path | None = None,
) -> JobProgress:
    """Process a validated dataset incrementally with full checkpoint and resume support."""
    ctrl = control or JobControl()
    hub_cache = Path(model_cache_dir).expanduser() if model_cache_dir else None
    sys_info = system or detect_system_capabilities(
        workspace_dir=job_dir.parent, hub_cache_dir=hub_cache
    )
    cap = capability or evaluate_profile_capability(profile, sys_info)

    if runner_override is None and cap.is_blocked and not config.allow_risky_override:
        raise HardwareBlockedError(cap.reason)

    with ResourceLock(
        job_dir / ".lock",
        resource=f"job:{progress.job_id}",
        recover_stale=True,
    ):
        return _process_dataset_locked(
            job_dir=job_dir,
            config=config,
            profile=profile,
            input_records=input_records,
            progress=progress,
            logger=logger,
            sys_info=sys_info,
            cap=cap,
            ctrl=ctrl,
            runner_override=runner_override,
            progress_callback=progress_callback,
            retry_failed_only=retry_failed_only,
            model_cache_dir=model_cache_dir,
        )


def _process_dataset_locked(
    *,
    job_dir: Path,
    config: JobConfig,
    profile: ModelProfile,
    input_records: list[InputImageRecord],
    progress: JobProgress,
    logger: logging.Logger,
    sys_info: SystemCapabilities,
    cap: CapabilityResult,
    ctrl: JobControl,
    runner_override: Any | None,
    progress_callback: Callable[[ProgressEvent], None] | None,
    retry_failed_only: bool,
    model_cache_dir: str | Path | None,
) -> JobProgress:

    progress.hardware_summary = {
        "platform_str": sys_info.platform_str,
        "python_version": sys_info.python_version,
        "pytorch_version": sys_info.pytorch_version,
        "cuda_available": sys_info.cuda_available,
        "gpu_name": sys_info.gpu_name,
        "vram_total_gb": sys_info.vram_total_gb,
        "vram_free_gb": sys_info.vram_free_gb,
        "capability_status": cap.status,
    }
    progress.total_images = len(input_records)

    images_dir = job_dir / "outputs" / "images"
    raw_images_dir = job_dir / "outputs" / "raw_images"
    previews_dir = job_dir / "outputs" / "previews"
    images_dir.mkdir(parents=True, exist_ok=True)
    raw_images_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    csv_path = job_dir / "manifest.csv"
    jsonl_path = job_dir / "manifest.jsonl"
    progress_path = job_dir / "progress.json"

    existing_records = load_manifest_jsonl(jsonl_path)
    manifest_by_sample: dict[str, ManifestRecord] = {
        rec.sample_id: rec for rec in existing_records
    }

    variant_tag = build_variant_tag(
        postprocess_enabled=config.postprocess.enabled,
        resize_scale=config.postprocess.resize_scale,
        jpeg_quality=config.postprocess.jpeg_quality,
        blur_radius=config.postprocess.blur_radius,
        output_format=config.postprocess.output_format,
    )
    final_ext = (
        config.postprocess.output_format
        if config.postprocess.enabled and config.postprocess.output_format
        else config.output_format
    )
    final_ext = final_ext.lower()
    class_label = classify_strength_band(config.mode, config.strength)

    progress.transition("running", reason="Processing started" if not retry_failed_only else "Retrying failed samples")
    save_progress_atomic(progress, progress_path)

    runner = (
        runner_override
        if runner_override is not None
        else _build_runner(config, profile, cap, cache_dir=model_cache_dir)
    )
    runner_loaded = False
    job_start = time.perf_counter()
    processed_this_run = 0
    resumed_skipped = 0

    def emit(msg: str) -> None:
        if progress_callback is None:
            return
        progress_callback(
            ProgressEvent(
                job_id=progress.job_id,
                state=progress.state,
                total=progress.total_images,
                completed=progress.completed_count,
                failed=progress.failed_count,
                skipped_resume=resumed_skipped,
                current_sample_id=progress.current_sample_id,
                current_filename=progress.current_filename,
                throughput_img_per_s=progress.throughput_img_per_s,
                eta_seconds=progress.eta_seconds,
                message=msg,
            )
        )

    try:
        runner.load()
        runner_loaded = True
        logger.info(
            "Model runner loaded: profile=%s model_id=%s mode=%s strength=%.2f",
            profile.id,
            profile.model_id,
            config.mode,
            config.strength,
        )

        for idx, input_rec in enumerate(input_records, start=1):
            if ctrl.cancel_event.is_set():
                progress.cancelled_count = max(
                    0,
                    len(input_records) - len(set(progress.completed_samples)) - len(progress.failed_samples),
                )
                progress.current_sample_id = None
                progress.current_filename = None
                progress.transition("cancelled", reason="Cancellation requested by user")
                save_progress_atomic(progress, progress_path)
                logger.warning("Job %s cancelled before %s.", progress.job_id, input_rec.sample_id)
                emit("Job cancelled; completed outputs preserved.")
                return progress

            if ctrl.pause_event.is_set():
                progress.current_sample_id = None
                progress.current_filename = None
                progress.transition("paused", reason="Pause requested by user")
                save_progress_atomic(progress, progress_path)
                logger.info("Job %s paused before %s.", progress.job_id, input_rec.sample_id)
                emit("Job paused; completed outputs preserved.")
                return progress

            expected_filename = format_output_filename(
                sample_id=input_rec.sample_id,
                profile_id=profile.id,
                strength=config.strength,
                variant=variant_tag,
                output_format=final_ext,
            )
            expected_path = images_dir / expected_filename

            if config.resume or retry_failed_only:
                valid_done, _reason = verify_completed_sample(
                    input_rec, expected_path, manifest_by_sample
                )
                if valid_done:
                    resumed_skipped += 1
                    progress.resumed_skipped_count = resumed_skipped
                    if input_rec.sample_id not in progress.completed_samples:
                        progress.completed_samples.append(input_rec.sample_id)
                    progress.failed_samples.pop(input_rec.sample_id, None)
                    progress.completed_count = len(set(progress.completed_samples))
                    progress.failed_count = len(progress.failed_samples)
                    emit(f"Skipped verified output {expected_filename}")
                    continue

                if retry_failed_only and input_rec.sample_id not in progress.failed_samples:
                    # Only retry explicitly failed or missing items.
                    pass

            progress.current_sample_id = input_rec.sample_id
            progress.current_filename = input_rec.original_relative_path
            emit(f"Processing [{idx}/{len(input_records)}] {input_rec.original_relative_path}")

            src_path = Path(input_rec.extracted_path)
            orig_img = None
            inf_result = None
            final_img = None
            diff_img = None
            try:
                orig_img, _meta = load_and_normalize_image(src_path)
                sample_seed = derive_sample_seed(
                    src_path,
                    profile.id,
                    config.strength,
                    config.job_seed,
                    seed_policy=config.seed_policy,
                )

                inf_result = runner.run_image(
                    orig_img,
                    seed=sample_seed,
                    image_policy=config.image_policy,
                    strength=config.strength,
                    num_inference_steps=config.inference_steps,
                    scheduler_name=config.scheduler,
                    latent_mode=config.latent_mode,
                )

                # Save raw laundered output separately when post-processing is enabled.
                if config.postprocess.enabled:
                    raw_filename = format_output_filename(
                        sample_id=input_rec.sample_id,
                        profile_id=profile.id,
                        strength=config.strength,
                        variant="base",
                        output_format=config.output_format,
                    )
                    save_image_atomic(
                        inf_result.image,
                        raw_images_dir / raw_filename,
                        output_format=config.output_format,
                        jpeg_quality=config.jpeg_quality,
                    )
                    final_img, pp_ops, pp_fmt, pp_quality = apply_postprocessing(
                        inf_result.image,
                        config.postprocess,
                        config.output_format,
                    )
                    effective_quality = pp_quality if pp_quality is not None else config.jpeg_quality
                    effective_fmt = pp_fmt
                else:
                    final_img = inf_result.image
                    pp_ops = []
                    effective_fmt = config.output_format
                    effective_quality = (
                        config.jpeg_quality if effective_fmt in {"jpg", "jpeg", "webp"} else None
                    )

                save_image_atomic(
                    final_img,
                    expected_path,
                    output_format=effective_fmt,
                    jpeg_quality=effective_quality,
                )
                output_sha = compute_sha256_file(expected_path)

                quality_stats = compute_quality_metrics(orig_img, final_img)

                # Generate diagnostic preview files (kept outside images/ dataset directory).
                diff_img, diff_stats = generate_difference_map(orig_img, final_img)
                preview_orig_path = previews_dir / f"{input_rec.sample_id}_orig.png"
                preview_laun_path = previews_dir / f"{input_rec.sample_id}_laundered.png"
                preview_diff_path = previews_dir / f"{input_rec.sample_id}_diff.png"
                save_image_atomic(orig_img, preview_orig_path, output_format="png")
                save_image_atomic(final_img, preview_laun_path, output_format="png")
                save_image_atomic(diff_img, preview_diff_path, output_format="png")

                if config.export_diagnostic_diff:
                    diag_dir = job_dir / "outputs" / "diagnostic_diffs"
                    diag_dir.mkdir(parents=True, exist_ok=True)
                    save_image_atomic(
                        diff_img,
                        diag_dir / f"{input_rec.sample_id}__diff.png",
                        output_format="png",
                    )

                progress.last_preview = {
                    "sample_id": input_rec.sample_id,
                    "original_path": str(preview_orig_path),
                    "laundered_path": str(preview_laun_path),
                    "diff_path": str(preview_diff_path),
                    "duration_s": inf_result.duration_s,
                    "input_dimensions": f"{orig_img.size[0]}x{orig_img.size[1]}",
                    "output_dimensions": f"{final_img.size[0]}x{final_img.size[1]}",
                    "diff_stats": diff_stats,
                }

                manifest_rec = ManifestRecord(
                    sample_id=input_rec.sample_id,
                    parent_id=input_rec.parent_id,
                    original_filename=input_rec.original_filename,
                    original_relative_path=input_rec.original_relative_path,
                    output_filename=expected_filename,
                    class_label=class_label,
                    mode=inf_result.mode,
                    model_profile=profile.id,
                    model_id=inf_result.model_id,
                    vae_id=inf_result.vae_id,
                    checkpoint_revision=inf_result.checkpoint_revision,
                    strength=inf_result.strength,
                    num_inference_steps=inf_result.num_inference_steps,
                    scheduler=inf_result.scheduler,
                    prompt=inf_result.prompt,
                    negative_prompt=inf_result.negative_prompt,
                    seed=inf_result.seed,
                    seed_policy=config.seed_policy,
                    latent_mode=inf_result.latent_mode,
                    dtype=inf_result.dtype,
                    device=inf_result.device,
                    input_width=inf_result.input_width,
                    input_height=inf_result.input_height,
                    processed_width=inf_result.processed_width,
                    processed_height=inf_result.processed_height,
                    padding_left=inf_result.padding_left,
                    padding_right=inf_result.padding_right,
                    padding_top=inf_result.padding_top,
                    padding_bottom=inf_result.padding_bottom,
                    input_format=input_rec.input_format,
                    output_format=effective_fmt,
                    jpeg_quality=effective_quality,
                    postprocess_operations=pp_ops,
                    original_sha256=input_rec.original_sha256,
                    output_sha256=output_sha,
                    status="completed",
                    error_type=None,
                    error_message=None,
                    software_version=__version__,
                    created_at=utc_now_iso(),
                    job_id=progress.job_id,
                    duration_s=inf_result.duration_s,
                    mae=quality_stats["mae"],
                    psnr=quality_stats["psnr"],
                    ssim=quality_stats["ssim"],
                )
                manifest_by_sample[input_rec.sample_id] = manifest_rec
                write_manifest_atomic(list(manifest_by_sample.values()), csv_path, jsonl_path)

                if input_rec.sample_id not in progress.completed_samples:
                    progress.completed_samples.append(input_rec.sample_id)
                progress.failed_samples.pop(input_rec.sample_id, None)
                progress.completed_count = len(set(progress.completed_samples))
                progress.failed_count = len(progress.failed_samples)

                processed_this_run += 1
                elapsed = max(time.perf_counter() - job_start, 1e-6)
                progress.elapsed_seconds = round(elapsed, 2)
                progress.throughput_img_per_s = round(processed_this_run / elapsed, 3)
                remaining = len(input_records) - idx
                progress.eta_seconds = (
                    round(remaining / progress.throughput_img_per_s, 1)
                    if progress.throughput_img_per_s > 0
                    else None
                )
                save_progress_atomic(progress, progress_path)
                logger.info(
                    "Completed %s (%s -> %s) in %.3fs",
                    input_rec.sample_id,
                    input_rec.original_relative_path,
                    expected_filename,
                    inf_result.duration_s,
                )
                emit(f"Completed {expected_filename} ({inf_result.duration_s:.2f}s)")

            except (ImageValidationError, OutOfMemoryError, Exception) as exc:
                err_type = type(exc).__name__
                err_msg = getattr(exc, "user_message", str(exc))
                prev_retries = int(
                    progress.failed_samples.get(input_rec.sample_id, {}).get("retry_count", -1)
                )
                retry_count = prev_retries + 1
                tb_text = traceback.format_exc()
                logger.error(
                    "Failed sample %s (%s) [retry=%d]: %s: %s\n%s",
                    input_rec.sample_id,
                    input_rec.original_relative_path,
                    retry_count,
                    err_type,
                    err_msg,
                    tb_text,
                )

                fail_rec = ManifestRecord(
                    sample_id=input_rec.sample_id,
                    parent_id=input_rec.parent_id,
                    original_filename=input_rec.original_filename,
                    original_relative_path=input_rec.original_relative_path,
                    output_filename=None,
                    class_label=class_label,
                    mode=config.mode,
                    model_profile=profile.id,
                    model_id=profile.model_id,
                    vae_id=profile.vae_id,
                    checkpoint_revision=config.checkpoint_revision,
                    strength=config.strength,
                    num_inference_steps=config.inference_steps if config.mode == "img2img" else None,
                    scheduler=config.scheduler or profile.default_scheduler,
                    prompt="" if config.mode == "img2img" else None,
                    negative_prompt="" if config.mode == "img2img" else None,
                    seed=None,
                    seed_policy=config.seed_policy,
                    latent_mode=config.latent_mode if config.mode == "vae_encode_decode" else None,
                    dtype=config.dtype,
                    device=config.device,
                    input_width=input_rec.input_width,
                    input_height=input_rec.input_height,
                    processed_width=None,
                    processed_height=None,
                    padding_left=None,
                    padding_right=None,
                    padding_top=None,
                    padding_bottom=None,
                    input_format=input_rec.input_format,
                    output_format=effective_fmt,
                    jpeg_quality=effective_quality,
                    postprocess_operations=[],
                    original_sha256=input_rec.original_sha256,
                    output_sha256=None,
                    status="failed",
                    error_type=err_type,
                    error_message=err_msg,
                    software_version=__version__,
                    created_at=utc_now_iso(),
                    job_id=progress.job_id,
                )
                manifest_by_sample[input_rec.sample_id] = fail_rec
                write_manifest_atomic(list(manifest_by_sample.values()), csv_path, jsonl_path)

                progress.failed_samples[input_rec.sample_id] = {
                    "input_path": input_rec.original_relative_path,
                    "error_type": err_type,
                    "error_message": err_msg,
                    "traceback_log": str(job_dir / "logs" / "processing.log"),
                    "retry_count": retry_count,
                    "timestamp": utc_now_iso(),
                }
                progress.failed_count = len(progress.failed_samples)
                progress.completed_count = len(set(progress.completed_samples))
                save_progress_atomic(progress, progress_path)

                # Clear CUDA cache only on OOM recovery boundaries.
                if isinstance(exc, OutOfMemoryError):
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass

                emit(f"Failed {input_rec.original_relative_path}: {err_msg}")
            finally:
                if orig_img is not None:
                    orig_img.close()
                if final_img is not None and final_img is not orig_img:
                    final_img.close()
                if diff_img is not None:
                    diff_img.close()
                del orig_img, inf_result, final_img, diff_img

        progress.current_sample_id = None
        progress.current_filename = None
        progress.elapsed_seconds = round(time.perf_counter() - job_start, 2)
        progress.eta_seconds = 0.0
        final_state = "completed" if progress.failed_count == 0 else "completed_with_errors"
        progress.transition(final_state, reason="Dataset processing loop finished")
        save_progress_atomic(progress, progress_path)
        emit(
            f"Finished with status '{final_state}' "
            f"(completed={progress.completed_count}, failed={progress.failed_count})."
        )
        return progress
    except Exception as exc:
        progress.error_message = getattr(exc, "user_message", str(exc))
        logger.exception("Job %s aborted fatally: %s", progress.job_id, progress.error_message)
        if progress.state == "running":
            progress.transition("failed", reason=progress.error_message)
            save_progress_atomic(progress, progress_path)
        raise
    finally:
        if runner_loaded and hasattr(runner, "unload"):
            runner.unload()
