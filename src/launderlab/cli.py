"""Command-line interface for LaunderLab calling the shared core services."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from launderlab import __version__
from launderlab.config import JobConfig, PostprocessConfig, load_app_settings, load_job_config
from launderlab.dataset.validator import estimate_processing_seconds, validate_zip_dataset
from launderlab.errors import LaunderLabError
from launderlab.hardware.capability import evaluate_all_profiles, evaluate_profile_capability
from launderlab.hardware.detector import detect_system_capabilities
from launderlab.hardware.dry_run import run_profile_dry_run
from launderlab.jobs.manager import JobManager
from launderlab.jobs.processor import ProgressEvent
from launderlab.logging_config import configure_root_logging
from launderlab.models.registry import load_model_registry
from launderlab.packaging.output_zip import verify_output_zip
from launderlab.setup.first_run import execute_setup_wizard
from launderlab.startup_service import run_startup_checks
from launderlab.storage.cleanup import reset_application_data
from launderlab.storage.paths import resolve_storage_paths


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON output.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launderlab",
        description="LaunderLab: local-only Stable Diffusion laundering dataset generator.",
    )
    parser.add_argument("--version", action="version", version=f"launderlab {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # setup
    setup_p = subparsers.add_parser(
        "setup",
        help="Run hardware-aware first-run setup, model bundle selection, download, and validation.",
    )
    setup_p.add_argument(
        "--bundle",
        choices=["recommended", "basic", "standard", "research", "custom", "skip"],
        default="recommended",
        help="Model bundle preset to configure.",
    )
    setup_p.add_argument(
        "--profiles",
        nargs="*",
        default=None,
        help="Explicit profile IDs when --bundle custom is selected.",
    )
    setup_p.add_argument("--data-root", default=None, help="Persistent LaunderLab data directory.")
    setup_p.add_argument("--cache-dir", default=None, help="Hugging Face model cache directory.")
    setup_p.add_argument(
        "--download",
        action="store_true",
        help="Download selected models (without --download, saves setup and inspects cache only).",
    )
    setup_p.add_argument(
        "--accept-licenses",
        action="store_true",
        help="Acknowledge upstream Stable Diffusion model licences for selected downloads.",
    )
    setup_p.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip test-load and dry-run validation after download.",
    )
    _add_common_flags(setup_p)

    # doctor
    doctor_p = subparsers.add_parser("doctor", help="Inspect hardware, storage, and model capabilities.")
    doctor_p.add_argument("--workspace", default=None, help="Jobs workspace directory to inspect.")
    doctor_p.add_argument("--dry-run", action="store_true", help="Run synthetic dry-run on cached profiles.")
    doctor_p.add_argument("--profile", default=None, help="Limit dry-run to a specific profile ID.")
    doctor_p.add_argument("--allow-download", action="store_true", help="Allow downloading weights during dry-run.")
    _add_common_flags(doctor_p)

    # list-models
    models_p = subparsers.add_parser("list-models", help="List configured model profiles, readiness, and status.")
    models_p.add_argument("--workspace", default=None, help="Jobs workspace directory.")
    models_p.add_argument("--mode", choices=["vae_encode_decode", "img2img"], default=None)
    _add_common_flags(models_p)

    # validate
    val_p = subparsers.add_parser("validate", help="Safely inspect and validate an input dataset ZIP.")
    val_p.add_argument("--input", required=True, help="Path to input dataset ZIP.")
    val_p.add_argument("--profile", default=None, help="Optional model profile ID for dimension checks.")
    val_p.add_argument("--image-policy", default="pad_to_multiple_of_8")
    val_p.add_argument("--output-format", default="png")
    _add_common_flags(val_p)

    # estimate
    est_p = subparsers.add_parser("estimate", help="Validate ZIP and estimate runtime, disk, and capability.")
    est_p.add_argument("--input", required=True, help="Path to input dataset ZIP.")
    est_p.add_argument("--profile", default="sd15_vae", help="Model profile ID.")
    est_p.add_argument("--strength", type=float, default=0.0, help="Laundering strength.")
    est_p.add_argument("--inference-steps", type=int, default=20)
    est_p.add_argument("--output-format", default="png")
    _add_common_flags(est_p)

    # process
    proc_p = subparsers.add_parser("process", help="Validate and process a dataset ZIP into a job directory.")
    proc_p.add_argument("--config", default=None, help="Optional YAML job configuration file.")
    proc_p.add_argument("--input", default=None, help="Path to input dataset ZIP.")
    proc_p.add_argument("--output", default=None, help="Job output directory (e.g. runs/job_001).")
    proc_p.add_argument("--profile", default=None, help="Model profile ID.")
    proc_p.add_argument("--mode", choices=["vae_encode_decode", "img2img"], default=None)
    proc_p.add_argument("--strength", type=float, default=None, help="Laundering strength (0.0 for VAE).")
    proc_p.add_argument("--inference-steps", type=int, default=None)
    proc_p.add_argument("--scheduler", default=None)
    proc_p.add_argument("--seed-policy", choices=["derived", "fixed"], default=None)
    proc_p.add_argument("--job-seed", type=int, default=None)
    proc_p.add_argument("--latent-mode", choices=["mean", "sample"], default=None)
    proc_p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default=None)
    proc_p.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    proc_p.add_argument("--image-policy", choices=["pad_to_multiple_of_8", "center_crop", "resize"], default=None)
    proc_p.add_argument("--output-format", choices=["png", "jpg", "jpeg", "webp"], default=None)
    proc_p.add_argument("--jpeg-quality", type=int, default=None)
    proc_p.add_argument("--pp-resize-scale", type=float, default=None)
    proc_p.add_argument("--pp-jpeg-quality", type=int, default=None)
    proc_p.add_argument("--pp-blur-radius", type=float, default=None)
    proc_p.add_argument("--pp-format", default=None)
    proc_p.add_argument("--no-package", action="store_true", help="Skip automatic output ZIP packaging.")
    _add_common_flags(proc_p)

    # resume
    res_p = subparsers.add_parser("resume", help="Resume an interrupted, paused, or partially completed job.")
    res_p.add_argument("--job", required=True, help="Existing job directory path.")
    res_p.add_argument("--retry-failed", action="store_true", help="Retry failed samples.")
    res_p.add_argument("--no-package", action="store_true")
    _add_common_flags(res_p)

    # package
    pkg_p = subparsers.add_parser("package", help="Verify and package completed job outputs into a ZIP.")
    pkg_p.add_argument("--job", required=True, help="Existing job directory path.")
    pkg_p.add_argument("--output-zip", default=None, help="Optional destination ZIP path.")
    _add_common_flags(pkg_p)

    # verify-zip
    vzip_p = subparsers.add_parser("verify-zip", help="Verify an exported laundered_dataset.zip checksums and manifest.")
    vzip_p.add_argument("zip_path", nargs="?", default=None, help="Path to laundered_dataset.zip.")
    vzip_p.add_argument("--zip", dest="zip_flag", default=None, help="Path to laundered_dataset.zip.")
    _add_common_flags(vzip_p)

    # reset
    reset_p = subparsers.add_parser("reset", help="Destructively reset local LaunderLab application data.")
    reset_p.add_argument("--confirm", required=True, help="Must equal exact string DELETE to confirm.")
    reset_p.add_argument("--keep-models", action="store_true", help="Preserve downloaded Hugging Face models.")
    _add_common_flags(reset_p)

    # ui
    ui_p = subparsers.add_parser("ui", help="Launch the local Gradio interface (127.0.0.1).")
    ui_p.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    ui_p.add_argument("--port", type=int, default=7860, help="Bind port (default 7860).")
    ui_p.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not open a browser tab automatically.",
    )
    ui_p.add_argument(
        "--browser",
        action="store_true",
        default=False,
        help="Open the local UI automatically in the default browser.",
    )

    return parser


def _cmd_setup(args: argparse.Namespace) -> int:
    def _log_cb(pid: str, msg: str) -> None:
        if not args.json:
            print(f"[{pid}] {msg}", file=sys.stderr)

    res = execute_setup_wizard(
        bundle_choice=args.bundle,
        custom_profiles=args.profiles,
        data_root=args.data_root,
        model_cache_dir=args.cache_dir,
        accept_licenses=args.accept_licenses,
        run_downloads=bool(args.download and args.bundle != "skip"),
        run_validation=not args.no_validate,
        progress_callback=_log_cb,
    )

    if args.json:
        _emit_json(res.to_dict())
        return 0 if not res.errors else 2

    print("LaunderLab First-Run Setup")
    print("==========================")
    print(f"CUDA check:         {res.cuda_check.message}")
    print(f"Recommended bundle: {res.bundle.bundle_label}")
    print(f"Recommended IDs:    {', '.join(res.bundle.recommended_profiles) or 'None'}")
    print(f"Approx download:    {res.bundle.total_recommended_download_gb:.2f} GB")
    print(f"Data directory:     {res.setup_state.data_root}")
    print(f"Model cache dir:    {res.setup_state.model_cache_dir}")
    print(f"Setup completed:    {res.setup_state.completed}")
    print("\nModel Readiness:")
    for row in res.bundle.readiness_rows:
        print(
            f"  - {row.profile_id:13s} | {row.hardware_status:27s} | "
            f"cached={str(row.cached):5s} | loadable={str(row.loadable):5s} | "
            f"validated={str(row.runtime_validated):5s} | {row.recommendation}"
        )
    if res.errors:
        print("\nErrors:")
        for err in res.errors:
            print(f"  * {err['profile']} ({err['stage']}): {err['error']}")
        return 2
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    registry = load_model_registry()
    ws = Path(args.workspace).expanduser().resolve() if args.workspace else None
    overview = run_startup_checks(
        registry=registry,
        data_root=ws,
        workspace_override=ws,
    )
    paths = overview.paths
    system = overview.system
    startup = overview.startup
    cuda_check = overview.cuda_check

    dry_runs = {}
    if args.dry_run:
        targets = [registry.get(args.profile)] if args.profile else registry.list_profiles()
        for prof in targets:
            dry_runs[prof.id] = run_profile_dry_run(
                prof,
                system,
                allow_download=args.allow_download,
                cache_dir=paths.model_cache_dir,
            )
    caps = evaluate_all_profiles(system, registry=registry, dry_runs=dry_runs)
    bundle = overview.bundle

    if args.json:
        _emit_json(
            {
                "paths": paths.to_dict(),
                "system": system.to_dict(),
                "cuda_check": cuda_check.to_dict(),
                "setup_completed": not startup.needs_first_run_setup,
                "hardware_changed": startup.hardware_changed,
                "unfinished_jobs": startup.unfinished_jobs,
                "capabilities": {k: v.to_dict() for k, v in caps.items()},
                "model_records": {k: v.to_dict() for k, v in startup.model_records.items()},
                "recommended_bundle": bundle.to_dict(),
            }
        )
        return 0

    print("LaunderLab System Check")
    print("=======================")
    print(f"OS:            {system.platform_str}")
    print(f"Python:        {system.python_version}")
    print(f"PyTorch:       {system.pytorch_version} (CUDA={system.cuda_available}, version={system.cuda_version})")
    if system.cuda_available:
        print(
            f"GPU:           {system.gpu_name} ({system.gpu_compute_capability}, "
            f"kernel_compat={system.cuda_kernel_compatible})"
        )
        print(f"VRAM:          {system.vram_free_gb} GB free / {system.vram_total_gb} GB total ({system.vram_source})")
        print(f"CUDA Test:     {cuda_check.message}")
    else:
        print("GPU:           None (CPU-only fallback)")
    print(f"System RAM:    {system.ram_available_gb} GB available / {system.ram_total_gb} GB total")
    print(f"CPU cores:     {system.cpu_count}")
    print(f"Data Root:     {paths.data_root}")
    print(f"Model Cache:   {paths.model_cache_dir}")
    print(f"Jobs Dir:      {system.workspace_path} (writable={system.workspace_writable}, free={system.disk_free_gb} GB)")
    print(f"Setup Status:  {'Completed' if not startup.needs_first_run_setup else 'Pending first-run setup'}")
    if startup.unfinished_jobs:
        print(f"Unfinished:    {len(startup.unfinished_jobs)} incomplete job(s) found in {paths.jobs_dir}")

    print(f"\nRecommended Bundle: {bundle.bundle_label} -> {', '.join(bundle.recommended_profiles)}")
    print("\nModel Profile Capabilities & Readiness:")
    for pid, cap in caps.items():
        rec = startup.model_records[pid]
        print(
            f"  - {pid:13s} [{cap.status}] ({rec.status_label}): {cap.reason}"
        )
        if cap.restrictions:
            print(f"      restrictions: {', '.join(cap.restrictions)}")
        if cap.dry_run:
            dr = cap.dry_run
            print(
                f"      dry-run: passed={dr.passed} skipped={dr.skipped} "
                f"peak_vram={dr.peak_vram_gb} GB ({dr.reason})"
            )
    return 0


def _cmd_list_models(args: argparse.Namespace) -> int:
    registry = load_model_registry()
    ws = Path(args.workspace).expanduser().resolve() if args.workspace else None
    overview = run_startup_checks(
        registry=registry,
        data_root=ws,
        workspace_override=ws,
    )
    startup = overview.startup
    caps = overview.capabilities
    bundle = overview.bundle
    profiles = registry.list_profiles(mode=args.mode)

    if args.json:
        _emit_json(
            [
                {
                    "profile": p.to_dict(),
                    "capability": caps[p.id].to_dict(),
                    "cache": startup.model_records[p.id].to_dict(),
                    "recommendation": bundle.recommendations_by_profile.get(p.id),
                }
                for p in profiles
            ]
        )
        return 0

    for p in profiles:
        cap = caps[p.id]
        rec = startup.model_records[p.id]
        print(f"{p.id} | {p.label} | mode={p.mode} | model_id={p.model_id}")
        print(
            f"  hardware={cap.status} | readiness={rec.status_label} | "
            f"downloaded={rec.downloaded} | cached={rec.cached} | loadable={rec.loadable} | "
            f"validated={rec.runtime_validated} | approx_dl={p.approx_download_size_gb:.2f}GB"
        )
        print(f"  reason: {cap.reason}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    registry = load_model_registry()
    settings = load_app_settings()
    profile = registry.get(args.profile) if args.profile else None

    with tempfile.TemporaryDirectory(prefix="launderlab_val_") as tmp_dir:
        report = validate_zip_dataset(
            Path(args.input).expanduser().resolve(),
            Path(tmp_dir) / "extracted",
            profile=profile,
            image_policy=args.image_policy,
            output_format=args.output_format,
            max_archive_size_mb=settings.max_archive_size_mb,
            max_extracted_size_mb=settings.max_extracted_size_mb,
            max_image_pixels=settings.max_image_pixels,
        )

    if args.json:
        _emit_json(report.to_dict(include_records=False))
        return 0

    print(report.summary_text())
    if report.unsupported_files:
        print(f"Unsupported files: {report.unsupported_files[:20]}")
    if report.corrupted_images:
        print(f"Corrupted images: {report.corrupted_images[:20]}")
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    registry = load_model_registry()
    settings = load_app_settings()
    profile = registry.get(args.profile)
    profile.supports_strengths.validate(args.strength, profile.mode)
    if profile.mode == "img2img":
        if args.inference_steps < 1 or args.inference_steps > 200:
            raise LaunderLabError(
                f"inference_steps must be between 1 and 200 for img2img, got {args.inference_steps}."
            )
        if int(args.inference_steps * args.strength) < 1:
            raise LaunderLabError(
                f"With strength={args.strength:.2f} and inference_steps={args.inference_steps}, "
                "effective denoising steps would be 0. Increase inference_steps."
            )
    system = detect_system_capabilities(
        workspace_dir=settings.workspace_dir,
        registry=registry,
        hub_cache_dir=Path(settings.model_cache_dir).expanduser(),
    )
    cap = evaluate_profile_capability(profile, system)

    with tempfile.TemporaryDirectory(prefix="launderlab_est_") as tmp_dir:
        report = validate_zip_dataset(
            Path(args.input).expanduser().resolve(),
            Path(tmp_dir) / "extracted",
            profile=profile,
            output_format=args.output_format,
            max_archive_size_mb=settings.max_archive_size_mb,
            max_extracted_size_mb=settings.max_extracted_size_mb,
            max_image_pixels=settings.max_image_pixels,
            device=cap.recommended_device,
            strength=args.strength,
            inference_steps=args.inference_steps,
        )
        est_seconds = estimate_processing_seconds(
            report.valid_records,
            profile=profile,
            device=cap.recommended_device,
            strength=args.strength,
            inference_steps=args.inference_steps,
        )

    payload = {
        "profile": profile.id,
        "capability": cap.to_dict(),
        "validation": report.to_dict(include_records=False),
        "estimated_duration_seconds": est_seconds,
    }
    if args.json:
        _emit_json(payload)
        return 0

    print(report.summary_text())
    print(f"Profile capability: {cap.status} — {cap.reason}")
    print(f"Estimated processing time: ~{est_seconds:.1f} s ({cap.recommended_device})")
    return 0


def _build_config_from_process_args(args: argparse.Namespace) -> JobConfig:
    registry = load_model_registry()
    if args.config:
        cfg = load_job_config(Path(args.config).expanduser().resolve(), registry=registry)
    else:
        if not args.input or not args.output:
            raise LaunderLabError(
                "process requires either --config or both --input and --output."
            )
        profile_id = args.profile or "sd15_vae"
        prof = registry.get(profile_id)
        cfg = JobConfig(
            input_zip=args.input,
            output_dir=args.output,
            profile=profile_id,
            mode=args.mode or prof.mode,
            strength=args.strength if args.strength is not None else (0.0 if prof.mode == "vae_encode_decode" else 0.10),
        )

    if args.input is not None:
        cfg.input_zip = args.input
    if args.output is not None:
        cfg.output_dir = args.output
    if args.profile is not None:
        cfg.profile = args.profile
        if args.mode is None and args.config is None:
            cfg.mode = registry.get(args.profile).mode
    if args.mode is not None:
        cfg.mode = args.mode
    if args.strength is not None:
        cfg.strength = args.strength
    if args.inference_steps is not None:
        cfg.inference_steps = args.inference_steps
    if args.scheduler is not None:
        cfg.scheduler = args.scheduler
    if args.seed_policy is not None:
        cfg.seed_policy = args.seed_policy
    if args.job_seed is not None:
        cfg.job_seed = args.job_seed
    if args.latent_mode is not None:
        cfg.latent_mode = args.latent_mode
    if args.dtype is not None:
        cfg.dtype = args.dtype
    if args.device is not None:
        cfg.device = args.device
    if args.image_policy is not None:
        cfg.image_policy = args.image_policy
    if args.output_format is not None:
        cfg.output_format = args.output_format
    if args.jpeg_quality is not None:
        cfg.jpeg_quality = args.jpeg_quality

    if any(
        val is not None
        for val in (args.pp_resize_scale, args.pp_jpeg_quality, args.pp_blur_radius, args.pp_format)
    ):
        cfg.postprocess = PostprocessConfig(
            enabled=True,
            resize_scale=args.pp_resize_scale,
            jpeg_quality=args.pp_jpeg_quality,
            blur_radius=args.pp_blur_radius,
            output_format=args.pp_format,
        )

    cfg.validate(registry=registry)
    return cfg


def _print_progress_line(event: ProgressEvent) -> None:
    print(
        f"[{event.completed}/{event.total} failed={event.failed}] {event.message}",
        file=sys.stderr,
    )


def _cmd_process(args: argparse.Namespace) -> int:
    cfg = _build_config_from_process_args(args)
    manager = JobManager()
    job_dir, _ = manager.create_job(cfg)
    report, _ = manager.validate_job(job_dir)
    if not args.json:
        print(report.summary_text(), file=sys.stderr)

    progress, pkg = manager.run_job(
        job_dir,
        progress_callback=None if args.json else _print_progress_line,
        auto_package=not args.no_package,
    )

    payload = {
        "job_dir": str(job_dir),
        "progress": progress.to_dict(),
        "package": {
            "zip_path": str(pkg.zip_path),
            "image_count": pkg.image_count,
            "checksum_count": pkg.checksum_count,
            "verified": pkg.verified,
        }
        if pkg
        else None,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Job {progress.job_id} finished: state={progress.state}, "
            f"completed={progress.completed_count}, failed={progress.failed_count}"
        )
        if pkg:
            print(f"Packaged ZIP: {pkg.zip_path} (verified={pkg.verified})")
    return 0 if progress.state == "completed" else 2


def _cmd_resume(args: argparse.Namespace) -> int:
    manager = JobManager()
    job_dir = Path(args.job).expanduser().resolve()
    progress, pkg = manager.run_job(
        job_dir,
        progress_callback=None if args.json else _print_progress_line,
        retry_failed_only=args.retry_failed,
        auto_package=not args.no_package,
    )
    payload = {
        "job_dir": str(job_dir),
        "progress": progress.to_dict(),
        "package": {"zip_path": str(pkg.zip_path), "verified": pkg.verified} if pkg else None,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Resumed {progress.job_id}: state={progress.state}, "
            f"completed={progress.completed_count}, failed={progress.failed_count}, "
            f"skipped_verified={progress.resumed_skipped_count}"
        )
    return 0 if progress.state == "completed" else 2


def _cmd_package(args: argparse.Namespace) -> int:
    manager = JobManager()
    job_dir = Path(args.job).expanduser().resolve()
    out_zip = Path(args.output_zip).expanduser().resolve() if args.output_zip else None
    pkg = manager.package_job(job_dir, output_zip=out_zip)
    payload = {
        "zip_path": str(pkg.zip_path),
        "image_count": pkg.image_count,
        "manifest_completed_count": pkg.manifest_completed_count,
        "checksum_count": pkg.checksum_count,
        "verified": pkg.verified,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Packaged {pkg.zip_path}: images={pkg.image_count}, "
            f"checksums={pkg.checksum_count}, verified={pkg.verified}"
        )
    return 0


def _cmd_verify_zip(args: argparse.Namespace) -> int:
    target = args.zip_flag or args.zip_path
    if not target:
        raise LaunderLabError("verify-zip requires a ZIP path (e.g. launderlab verify-zip path/to/laundered_dataset.zip).")
    res = verify_output_zip(Path(target).expanduser().resolve())
    payload = {
        "zip_path": str(res.zip_path),
        "image_count": res.image_count,
        "manifest_completed_count": res.manifest_completed_count,
        "checksum_count": res.checksum_count,
        "verified": res.verified,
    }
    if args.json:
        _emit_json(payload)
    else:
        print(
            f"Verified {res.zip_path}: images={res.image_count}, "
            f"checksums={res.checksum_count}, ok={res.verified}"
        )
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    paths = resolve_storage_paths()
    res = reset_application_data(
        paths,
        confirmation_text=args.confirm,
        delete_models=not args.keep_models,
    )
    if args.json:
        _emit_json(res)
    else:
        print(
            f"Reset complete: deleted {res['deleted_count']} path(s) "
            f"(deleted_models={res['deleted_models']})."
        )
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from launderlab.ui.gradio_app import launch_app

    open_browser = bool(args.browser and not args.no_browser)
    launch_app(server_name=args.host, server_port=args.port, open_browser=open_browser)
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_root_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    use_json = bool(getattr(args, "json", False))

    handlers = {
        "setup": _cmd_setup,
        "doctor": _cmd_doctor,
        "list-models": _cmd_list_models,
        "validate": _cmd_validate,
        "estimate": _cmd_estimate,
        "process": _cmd_process,
        "resume": _cmd_resume,
        "package": _cmd_package,
        "verify-zip": _cmd_verify_zip,
        "reset": _cmd_reset,
        "ui": _cmd_ui,
    }

    try:
        return handlers[args.command](args)
    except LaunderLabError as exc:
        if use_json:
            _emit_json({"error": type(exc).__name__, "message": exc.user_message})
        else:
            print(f"Error: {exc.user_message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
