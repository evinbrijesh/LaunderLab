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
from launderlab.errors import ConfigValidationError, LaunderLabError
from launderlab.hardware.capability import evaluate_all_profiles, evaluate_profile_capability
from launderlab.hardware.detector import detect_system_capabilities
from launderlab.hardware.dry_run import run_profile_dry_run
from launderlab.jobs.manager import JobManager
from launderlab.jobs.processor import ProgressEvent
from launderlab.logging_config import configure_root_logging
from launderlab.models.registry import load_model_registry
from launderlab.packaging.output_zip import verify_output_zip
from launderlab.setup.first_run import execute_setup_wizard
from launderlab.setup.offline_bundle import (
    BundleExportPlan,
    export_model_bundle,
    import_model_bundle,
    verify_cached_models,
    verify_model_bundle,
)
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
    doctor_p.add_argument("--cache-dir", default=None, help="Override persistent model cache directory.")
    doctor_p.add_argument("--dry-run", action="store_true", help="Run synthetic dry-run on cached profiles.")
    doctor_p.add_argument("--profile", default=None, help="Limit dry-run to a specific profile ID.")
    doctor_p.add_argument("--allow-download", action="store_true", help="Allow downloading weights during dry-run.")
    doctor_p.add_argument(
        "--allow-pickle-weights",
        action="store_true",
        help="Allow loading legacy PyTorch .bin pickle weights (unsafe on untrusted checkpoints).",
    )
    _add_common_flags(doctor_p)

    # list-models
    models_p = subparsers.add_parser("list-models", help="List configured model profiles, readiness, and status.")
    models_p.add_argument("--workspace", default=None, help="Jobs workspace directory.")
    models_p.add_argument("--cache-dir", default=None, help="Override persistent model cache directory.")
    models_p.add_argument("--mode", choices=["vae_encode_decode", "img2img"], default=None)
    _add_common_flags(models_p)

    # models (offline model bundle management)
    m_root = subparsers.add_parser(
        "models",
        help="List, export, import offline, and verify Stable Diffusion model bundles.",
        description=(
            "Manage local and offline portable Stable Diffusion model bundles.\n\n"
            "Examples:\n"
            "  python -m launderlab models list\n"
            "  python -m launderlab models export --profiles sd15_vae,sd15_img2img --output launderlab_models_sd15.tar.zst\n"
            "  python -m launderlab models import --input launderlab_models_sd15.tar.zst --offline\n"
            "  python -m launderlab models verify\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    m_sub = m_root.add_subparsers(dest="models_action", required=True)

    m_list = m_sub.add_parser("list", help="List configured model profiles, readiness, and cache location.")
    m_list.add_argument("--workspace", default=None, help="Persistent data root or jobs workspace.")
    m_list.add_argument("--cache-dir", default=None, help="Override persistent model cache directory.")
    m_list.add_argument("--mode", choices=["vae_encode_decode", "img2img"], default=None)
    _add_common_flags(m_list)

    m_exp = m_sub.add_parser(
        "export",
        help="Export downloaded and validated model profiles into a portable offline bundle (.tar.zst or .tar.gz).",
    )
    m_exp.add_argument(
        "--profiles",
        nargs="+",
        required=True,
        help="Comma-separated or space-separated profile IDs (e.g. sd15_vae,sd15_img2img).",
    )
    m_exp.add_argument(
        "--output",
        required=True,
        help="Destination archive path (.tar.zst preferred, .tar.gz fallback supported).",
    )
    m_exp.add_argument("--data-root", default=None, help="Persistent LaunderLab data directory.")
    m_exp.add_argument("--cache-dir", default=None, help="Source Hugging Face model cache directory.")
    m_exp.add_argument("--yes", action="store_true", help="Skip confirmation prompt before writing archive.")
    m_exp.add_argument(
        "--allow-pickle-weights",
        action="store_true",
        help="Allow exporting legacy PyTorch .bin pickle weights instead of .safetensors only.",
    )
    _add_common_flags(m_exp)

    m_imp = m_sub.add_parser(
        "import",
        help="Verify and install an offline model bundle into the persistent cache with zero network access.",
    )
    m_imp.add_argument("--input", required=True, help="Path to portable bundle archive (.tar.zst or .tar.gz).")
    m_imp.add_argument(
        "--offline",
        action="store_true",
        default=True,
        help="Enforce strict offline Hugging Face / Diffusers mode (always enabled during bundle import).",
    )
    m_imp.add_argument("--data-root", default=None, help="Persistent LaunderLab data directory.")
    m_imp.add_argument("--cache-dir", default=None, help="Destination Hugging Face model cache directory.")
    m_imp.add_argument("--replace", action="store_true", help="Replace existing cached files/revisions if present.")
    m_imp.add_argument("--keep-existing", action="store_true", help="Keep already-cached files and verify them.")
    m_imp.add_argument(
        "--install-alongside",
        action="store_true",
        help="Install differing bundle revisions alongside existing snapshot revisions when possible.",
    )
    m_imp.add_argument("--yes", action="store_true", help="Accept non-destructive defaults without prompting.")
    m_imp.add_argument(
        "--no-dry-run",
        action="store_true",
        help="Skip hardware dry-run validation after offline loadability check.",
    )
    m_imp.add_argument(
        "--allow-pickle-weights",
        action="store_true",
        help="Allow importing/loading legacy PyTorch .bin pickle weights (RCE risk on untrusted archives).",
    )
    _add_common_flags(m_imp)

    m_ver = m_sub.add_parser(
        "verify",
        help="Verify locally cached models offline, or verify an exported offline model bundle archive.",
    )
    m_ver.add_argument(
        "--input",
        dest="archive_path",
        default=None,
        help="Optional portable bundle archive path to verify instead of the local cache.",
    )
    m_ver.add_argument(
        "--profiles",
        nargs="*",
        default=None,
        help="Optional profile IDs when verifying the local cache.",
    )
    m_ver.add_argument("--data-root", default=None, help="Persistent LaunderLab data directory.")
    m_ver.add_argument("--cache-dir", default=None, help="Hugging Face model cache directory.")
    m_ver.add_argument(
        "--no-dry-run",
        action="store_true",
        help="Skip hardware dry-run when verifying the local cache.",
    )
    m_ver.add_argument(
        "--allow-pickle-weights",
        action="store_true",
        help="Allow verifying legacy PyTorch .bin pickle weights (RCE risk on untrusted bundles).",
    )
    _add_common_flags(m_ver)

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
    proc_p.add_argument("--cache-dir", default=None, help="Override persistent model cache directory.")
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
    ui_p.add_argument("--data-root", default=None, help="Override persistent data root directory.")
    ui_p.add_argument("--cache-dir", default=None, help="Override persistent model cache directory.")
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
    ui_p.add_argument(
        "--insecure-lan",
        action="store_true",
        default=False,
        help="Explicitly allow binding a non-loopback host (requires per-session authentication).",
    )
    ui_p.add_argument(
        "--auth-token",
        default=None,
        help="Explicit UI password token (defaults to LAUNDERLAB_UI_TOKEN or a random per-launch token).",
    )
    ui_p.add_argument(
        "--no-auth",
        action="store_true",
        default=False,
        help="Disable UI authentication prompt (allowed only on loopback addresses like 127.0.0.1).",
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
    cache_dir = getattr(args, "cache_dir", None)
    overview = run_startup_checks(
        registry=registry,
        data_root=ws,
        model_cache_dir=cache_dir,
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
                allow_pickle_weights=bool(getattr(args, "allow_pickle_weights", False)),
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
    print(f"Outputs Dir:   {paths.outputs_dir}")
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


def _parse_profile_args(raw_profiles: list[str] | None) -> list[str]:
    if not raw_profiles:
        return []
    out: list[str] = []
    for item in raw_profiles:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
    return out


def _cmd_list_models(args: argparse.Namespace) -> int:
    registry = load_model_registry()
    ws = Path(args.workspace).expanduser().resolve() if getattr(args, "workspace", None) else None
    cache_dir = getattr(args, "cache_dir", None)
    overview = run_startup_checks(
        registry=registry,
        data_root=ws,
        model_cache_dir=cache_dir,
        workspace_override=ws,
    )
    startup = overview.startup
    caps = overview.capabilities
    bundle = overview.bundle
    profiles = registry.list_profiles(mode=getattr(args, "mode", None))

    if args.json:
        rows = [
            {
                "profile": p.to_dict(),
                "capability": caps[p.id].to_dict(),
                "cache": startup.model_records[p.id].to_dict(),
                "recommendation": bundle.recommendations_by_profile.get(p.id),
                "model_cache_dir": str(overview.paths.model_cache_dir),
            }
            for p in profiles
        ]
        if getattr(args, "command", "") == "list-models":
            _emit_json(rows)
        else:
            _emit_json(
                {
                    "data_root": str(overview.paths.data_root),
                    "model_cache_dir": str(overview.paths.model_cache_dir),
                    "models": rows,
                }
            )
        return 0

    print(f"Model Cache: {overview.paths.model_cache_dir}")
    for p in profiles:
        cap = caps[p.id]
        rec = startup.model_records[p.id]
        print(f"{p.id} | {p.label} | mode={p.mode} | model_id={p.model_id}")
        print(
            f"  hardware={cap.status} | readiness={rec.status_label} | "
            f"downloaded={rec.downloaded} | cached={rec.cached} | loadable={rec.loadable} | "
            f"validated={rec.runtime_validated} | rev={rec.revision or '-'} | approx_dl={p.approx_download_size_gb:.2f}GB"
        )
        print(f"  reason: {cap.reason}")
    return 0


def _confirm_export_cli(plan: BundleExportPlan) -> bool:
    print("LaunderLab Offline Model Export Plan")
    print("====================================")
    print(f"Source cache:    {plan.source_cache_dir}")
    print(f"Destination:     {plan.destination_path} (format={plan.archive_format})")
    print(f"Total files:     {plan.total_files}")
    print(f"Payload size:    {plan.total_payload_bytes / (1024**3):.2f} GB ({plan.total_payload_bytes:,} bytes)")
    print(f"Free disk space: {plan.available_disk_bytes / (1024**3):.2f} GB")
    print("Profiles:")
    for item in plan.items:
        print(
            f"  - {item.profile.id} | rev={item.revision} | "
            f"files={len(item.required_files)} | size={item.total_bytes / (1024**3):.2f} GB"
        )
    if not sys.stdin.isatty():
        return False
    reply = input("Proceed with export? [y/N]: ").strip().lower()
    return reply in {"y", "yes"}


def _cli_conflict_resolver(profile_id: str, existing_rev: str | None, bundle_rev: str) -> str:
    print(f"\nConflict detected: '{profile_id}' is already cached.")
    print(f"  Existing revision: {existing_rev or 'unknown'}")
    print(f"  Bundle revision:   {bundle_rev}")
    if existing_rev == bundle_rev:
        reply = input("Choose [k]eep existing, [v]erify existing, [r]eplace, or [c]ancel [k]: ").strip().lower()
        if reply in {"", "k", "keep", "v", "verify"}:
            return "keep"
        if reply in {"r", "replace"}:
            return "replace"
        return "cancel"
    print("  WARNING: Replacing a different revision may affect reproducibility.")
    reply = input("Choose [k]eep existing, [a]install alongside, [r]eplace, or [c]ancel [k]: ").strip().lower()
    if reply in {"", "k", "keep"}:
        return "keep"
    if reply in {"a", "alongside"}:
        return "alongside"
    if reply in {"r", "replace"}:
        return "replace"
    return "cancel"


def _cmd_models(args: argparse.Namespace) -> int:
    action = args.models_action
    if action == "list":
        return _cmd_list_models(args)

    if action == "export":
        profiles = _parse_profile_args(args.profiles)
        if not profiles:
            raise ConfigValidationError("Specify at least one profile ID via --profiles.")
        result = export_model_bundle(
            profiles,
            args.output,
            data_root=args.data_root,
            model_cache_dir=args.cache_dir,
            require_validated=True,
            auto_confirm=bool(args.yes),
            allow_pickle_weights=bool(getattr(args, "allow_pickle_weights", False)),
            confirm_callback=None if args.json else _confirm_export_cli,
        )
        if args.json:
            _emit_json(result.to_dict())
            return 0
        print("\nOffline model bundle exported.")
        print(f"Archive:     {result.archive_path} ({result.archive_size_bytes / (1024**3):.2f} GB)")
        print(f"Format:      {result.archive_format}")
        print(f"Files:       {result.total_files}")
        print(f"SHA-256:     {result.archive_sha256}")
        print(f"Checksum:    {result.sidecar_sha256_path}")
        print(f"Profiles:    {', '.join(p.profile_id for p in result.manifest.profiles)}")
        return 0

    if action == "import":
        chosen_flags = [
            name
            for name, flag in (
                ("replace", args.replace),
                ("keep", args.keep_existing),
                ("alongside", args.install_alongside),
            )
            if flag
        ]
        if len(chosen_flags) > 1:
            raise ConfigValidationError(
                "Pass at most one of --replace, --keep-existing, or --install-alongside."
            )
        policy = chosen_flags[0] if chosen_flags else "ask"
        resolver = None
        if policy == "ask" and not args.yes and not args.json and sys.stdin.isatty():
            resolver = _cli_conflict_resolver
        imp_res = import_model_bundle(
            args.input,
            data_root=args.data_root,
            model_cache_dir=args.cache_dir,
            conflict_policy=policy,
            conflict_resolver=resolver,
            run_dry_run=not args.no_dry_run,
            allow_pickle_weights=bool(getattr(args, "allow_pickle_weights", False)),
        )
        if args.json:
            _emit_json(imp_res.to_dict())
            return 0 if all(r.final_status != "Failed" for r in imp_res.results) else 2

        print("Offline model bundle verified.")
        print(f"\nIncluded profiles: {', '.join(imp_res.included_profiles)}")
        print(f"Files:             {imp_res.file_count}")
        print(f"Archive size:      {imp_res.archive_size_bytes / (1024**3):.2f} GB")
        print(f"Destination:       {imp_res.destination_cache_dir}")
        print(f"Hardware:          {imp_res.hardware_gpu or 'CPU only'} (VRAM={imp_res.hardware_vram_gb or 0.0} GB)")
        print("\nResults:")
        for row in imp_res.results:
            vram_txt = f", peak_vram={row.peak_vram_gb} GB" if row.peak_vram_gb is not None else ""
            print(
                f"  - {row.profile_id}: {row.final_status} "
                f"(files_verified={row.files_verified}, loadable={row.loadable}, "
                f"validated={row.runtime_validated}{vram_txt}) -> {row.reason}"
            )
        for pid in imp_res.not_included_profiles:
            print(f"  - {pid}: not included")
        for warn in imp_res.warnings:
            print(f"  Warning: {warn}")
        print("\nImport complete.")
        print("No internet connection was required.")
        print("Note: Model bundles contain weights/configs only; target machines still need local Python, PyTorch, and CUDA dependencies.")
        return 0 if all(r.final_status != "Failed" for r in imp_res.results) else 2

    if action == "verify":
        if args.archive_path:
            ver_res = verify_model_bundle(
                args.archive_path,
                data_root=args.data_root,
                model_cache_dir=args.cache_dir,
                allow_pickle_weights=bool(getattr(args, "allow_pickle_weights", False)),
            )
        else:
            ver_res = verify_cached_models(
                profile_ids=_parse_profile_args(args.profiles) or None,
                data_root=args.data_root,
                model_cache_dir=args.cache_dir,
                run_dry_run=not args.no_dry_run,
                allow_pickle_weights=bool(getattr(args, "allow_pickle_weights", False)),
            )
        if args.json:
            _emit_json(ver_res.to_dict())
            return 0 if ver_res.verified else 2

        if ver_res.mode == "archive":
            print(f"Archive verified: {ver_res.archive_path}")
            print(f"Archive SHA-256:  {ver_res.archive_sha256}")
            print(f"Files verified:   {ver_res.file_count}")
            for row in ver_res.results:
                print(
                    f"  - {row.profile_id}: {row.final_status} "
                    f"(rev={row.revision}, files_verified={row.files_verified}, "
                    f"hardware_compatible={row.hardware_compatible}) -> {row.reason}"
                )
        else:
            print(f"Offline Model Cache Verification ({ver_res.destination_cache_dir})")
            for row in ver_res.results:
                print(
                    f"  - {row.profile_id}: {row.final_status} "
                    f"(downloaded={row.downloaded}, cached={row.cached}, "
                    f"loadable={row.loadable}, validated={row.runtime_validated}) -> {row.reason}"
                )
        if ver_res.errors:
            print("\nVerification errors:")
            for err in ver_res.errors:
                print(f"  * {err}")
            return 2
        return 0

    raise ConfigValidationError(f"Unsupported models action '{action}'.")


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
    settings = load_app_settings()
    if getattr(args, "cache_dir", None):
        settings.model_cache_dir = str(Path(args.cache_dir).expanduser().resolve())
    manager = JobManager(settings=settings)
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
    launch_app(
        server_name=args.host,
        server_port=args.port,
        open_browser=open_browser,
        data_root=getattr(args, "data_root", None),
        cache_dir=getattr(args, "cache_dir", None),
        allow_lan=bool(getattr(args, "insecure_lan", False)),
        auth_token=getattr(args, "auth_token", None),
        no_auth=bool(getattr(args, "no_auth", False)),
    )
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
        "models": _cmd_models,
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
