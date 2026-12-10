"""Local-only Gradio web interface backed by LaunderLab core and persistent storage services."""

from __future__ import annotations

import html
import threading
from pathlib import Path
from typing import Any

import gradio as gr

from launderlab import __version__
from launderlab.config import (
    AppSettings,
    JobConfig,
    PostprocessConfig,
    classify_strength_band,
    load_app_settings,
    save_app_settings,
)
from launderlab.errors import LaunderLabError
from launderlab.hardware.capability import (
    CapabilityResult,
    evaluate_all_profiles,
    evaluate_profile_capability,
)
from launderlab.hardware.detector import SystemCapabilities, detect_system_capabilities
from launderlab.hardware.dry_run import run_profile_dry_run
from launderlab.jobs.checkpoint import load_progress
from launderlab.jobs.manager import JobManager
from launderlab.jobs.processor import JobControl
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.setup.first_run import execute_setup_wizard
from launderlab.setup.wizard import (
    BundleRecommendation,
    CudaCheckResult,
    recommend_model_bundle,
    run_cuda_smoke_check,
    validate_downloaded_profile,
)
from launderlab.storage.cleanup import cleanup_tmp_dir, reset_application_data
from launderlab.storage.model_cache import (
    ModelCacheRecord,
    delete_cached_model,
    refresh_model_cache_records,
)
from launderlab.storage.paths import StoragePaths, resolve_storage_paths
from launderlab.storage.persistent_state import StartupScanResult, scan_startup_state

CUSTOM_CSS = """
.status-card { padding: 12px 14px; border-radius: 10px; border: 1px solid #d4d4d8; margin-bottom: 8px; }
.badge-available { color: #166534; font-weight: 700; }
.badge-restricted { color: #9a3412; font-weight: 700; }
.badge-experimental { color: #854d0e; font-weight: 700; }
.badge-blocked { color: #991b1b; font-weight: 700; }
.progress-wrap { width: 100%; background: #e4e4e7; border-radius: 8px; height: 14px; overflow: hidden; margin: 6px 0; }
.progress-fill { background: #2563eb; height: 100%; transition: width 0.25s ease; }
"""


class ActiveJobCoordinator:
    """Coordinates a single local background processing thread for the UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.control: JobControl | None = None
        self.job_dir: Path | None = None
        self.last_error: str | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self.thread is not None and self.thread.is_alive()

    def start_background(
        self,
        *,
        manager: JobManager,
        job_dir: Path,
        system: SystemCapabilities,
        capability: CapabilityResult,
        retry_failed_only: bool = False,
    ) -> None:
        with self._lock:
            if self.thread is not None and self.thread.is_alive():
                raise LaunderLabError("A job is already running in this LaunderLab session.")
            ctrl = JobControl()
            self.control = ctrl
            self.job_dir = job_dir
            self.last_error = None

            def _worker() -> None:
                try:
                    manager.run_job(
                        job_dir,
                        system=system,
                        capability=capability,
                        control=ctrl,
                        retry_failed_only=retry_failed_only,
                    )
                except LaunderLabError as exc:
                    self.last_error = exc.user_message
                except Exception as exc:
                    self.last_error = f"Unexpected processing error: {exc}"

            t = threading.Thread(target=_worker, daemon=True, name=f"launderlab-{job_dir.name}")
            self.thread = t
            t.start()

    def request_pause(self) -> str:
        with self._lock:
            if self.control and self.thread and self.thread.is_alive():
                self.control.request_pause()
                return "Pause requested; job will stop cleanly after the current image."
            return "No active job is currently running."

    def request_cancel(self) -> str:
        with self._lock:
            if self.control and self.thread and self.thread.is_alive():
                self.control.request_cancel()
                return "Cancellation requested; job will preserve completed outputs after current image."
            return "No active job is currently running."


def _badge_class(status: str) -> str:
    return {
        "available": "badge-available",
        "available_with_restrictions": "badge-restricted",
        "experimental": "badge-experimental",
        "blocked": "badge-blocked",
    }.get(status, "")


def _format_profile_choices(
    profiles: list[ModelProfile],
    caps: dict[str, CapabilityResult],
    model_records: dict[str, ModelCacheRecord] | None = None,
) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    tag_map = {
        "available": "AVAILABLE",
        "available_with_restrictions": "RESTRICTED",
        "experimental": "EXPERIMENTAL",
        "blocked": "BLOCKED (Disabled)",
    }
    for prof in profiles:
        cap = caps[prof.id]
        tag = tag_map.get(cap.status, cap.status.upper())
        rec = model_records.get(prof.id) if model_records else None
        ready_tag = ""
        if rec is not None and not cap.is_blocked:
            ready_tag = " | Validated" if rec.runtime_validated else (" | Cached" if rec.cached else " | Not downloaded")
        choices.append((f"[{tag}{ready_tag}] {prof.label} ({prof.id})", prof.id))
    return choices


def _render_capability_card_html(
    profile: ModelProfile,
    cap: CapabilityResult,
    all_mode_profiles: list[ModelProfile],
    all_caps: dict[str, CapabilityResult],
    model_records: dict[str, ModelCacheRecord] | None = None,
) -> str:
    cls = _badge_class(cap.status)
    restrictions_html = (
        f"<div><strong>Restrictions:</strong> {html.escape('; '.join(cap.restrictions))}</div>"
        if cap.restrictions
        else ""
    )
    rec = model_records.get(profile.id) if model_records else None
    if rec is not None:
        readiness_str = (
            f"{rec.status_label} (downloaded={rec.downloaded}, cached={rec.cached}, "
            f"loadable={rec.loadable}, validated={rec.runtime_validated})"
        )
    else:
        readiness_str = "Cached locally" if cap.cached_locally else "Will download on first run"
    license_text = html.escape(profile.license_note or "See upstream repository")

    others = []
    for p in all_mode_profiles:
        c = all_caps[p.id]
        o_cls = _badge_class(c.status)
        disabled_note = " — Disabled" if c.is_blocked else ""
        r_p = model_records.get(p.id) if model_records else None
        r_label = f" [{r_p.status_label}]" if r_p else ""
        others.append(
            f"<li><code>{html.escape(p.id)}</code>: "
            f"<span class='{o_cls}'>{html.escape(c.status)}{disabled_note}</span>"
            f"{html.escape(r_label)} — {html.escape(c.reason)}</li>"
        )

    return (
        f"<div class='status-card'>"
        f"<div><strong>{html.escape(profile.label)}</strong> — "
        f"<span class='{cls}'>{html.escape(cap.status.upper())}</span></div>"
        f"<div><strong>Model ID:</strong> <code>{html.escape(profile.model_id)}</code> | "
        f"<strong>VAE ID:</strong> <code>{html.escape(profile.vae_id)}</code></div>"
        f"<div><strong>Readiness:</strong> {html.escape(readiness_str)}</div>"
        f"<div><strong>Reason:</strong> {html.escape(cap.reason)}</div>"
        f"{restrictions_html}"
        f"<div><strong>Licence:</strong> {license_text}</div>"
        f"<details style='margin-top:6px'><summary>All profiles in this mode</summary>"
        f"<ul>{''.join(others)}</ul></details>"
        f"</div>"
    )


def _render_progress_html(
    completed: int,
    total: int,
    state: str,
    current_file: str | None,
    throughput: float,
    eta: float | None,
) -> str:
    pct = int(round((completed / total) * 100)) if total > 0 else 0
    eta_str = f"{eta:.1f}s" if eta is not None else "—"
    cur = html.escape(current_file or "Idle")
    return (
        f"<div><strong>State:</strong> {html.escape(state)} | "
        f"<strong>Progress:</strong> {completed}/{total} ({pct}%) | "
        f"<strong>Speed:</strong> {throughput:.2f} img/s | <strong>ETA:</strong> {eta_str}</div>"
        f"<div class='progress-wrap'><div class='progress-fill' style='width:{pct}%'></div></div>"
        f"<div><strong>Current file:</strong> <code>{cur}</code></div>"
    )


def _read_log_tail(log_path: Path, max_lines: int = 80) -> str:
    if not log_path.is_file():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _render_startup_banner_md(startup: StartupScanResult) -> str:
    alerts: list[str] = []
    if startup.needs_first_run_setup:
        alerts.append(
            "**First-Run Setup:** Please review your hardware scan, choose a recommended model bundle (or skip), "
            "and click **Download & Validate Selected Models** in the **Setup & Models** tab."
        )
    if startup.hardware_changed:
        reasons = "; ".join(startup.hardware_change_reasons)
        alerts.append(
            f"**Hardware Changed:** Detected changes since last setup ({reasons}). "
            "Re-run validation in **Setup & Models** or **System check**."
        )
    if startup.missing_selected_models:
        alerts.append(
            f"**Selected Models Missing:** {', '.join(startup.missing_selected_models)}. "
            "Re-download them in **Setup & Models** or switch to another profile."
        )
    if startup.unfinished_jobs:
        alerts.append(
            f"**Previous Jobs Found:** {len(startup.unfinished_jobs)} unfinished/resumable job(s) in "
            f"`{startup.paths.jobs_dir}`. Open **Job history** to resume or inspect."
        )
    if not alerts:
        return (
            f"**Workspace Ready:** Persistent data stored at `{startup.paths.data_root}` | "
            f"Model cache: `{startup.paths.model_cache_dir}`."
        )
    return "\n\n".join(f"> {a}" for a in alerts)


def _render_bundle_md(
    sys_info: SystemCapabilities,
    cuda_check: CudaCheckResult,
    bundle: BundleRecommendation,
    paths: StoragePaths,
) -> str:
    gpu_str = (
        f"{sys_info.gpu_name} ({sys_info.vram_total_gb:.2f} GB total, {sys_info.vram_free_gb:.2f} GB free)"
        if sys_info.cuda_available
        else "CPU-only (CUDA unavailable)"
    )
    rec_str = ", ".join(bundle.recommended_profiles) or "None"
    not_rec_str = ", ".join(bundle.not_recommended_profiles) or "None"
    blk_str = ", ".join(bundle.blocked_profiles) or "None"
    return (
        f"### System Detected & Bundle Recommendation\n"
        f"- **GPU / VRAM:** {gpu_str}\n"
        f"- **CUDA Check:** {cuda_check.message}\n"
        f"- **System RAM / Free Disk:** {sys_info.ram_total_gb:.1f} GB RAM | {sys_info.disk_free_gb:.1f} GB free\n"
        f"- **Persistent Data Root:** `{paths.data_root}`\n"
        f"- **Model Cache Directory:** `{paths.model_cache_dir}`\n"
        f"- **Recommended Bundle:** `{bundle.bundle_label}` -> **{rec_str}** "
        f"(approx. {bundle.total_recommended_download_gb:.2f} GB download for uncached items)\n"
        f"- **Not Recommended:** {not_rec_str} | **Blocked:** {blk_str}"
    )


def _readiness_table_rows(bundle: BundleRecommendation) -> list[list[Any]]:
    return [
        [
            r.profile_id,
            r.model_id,
            r.approx_download_size_gb,
            r.disk_usage_gb,
            r.hardware_status,
            "Yes" if r.downloaded else "No",
            "Yes" if r.cached else "No",
            "Yes" if r.loadable else "No",
            "Yes" if r.runtime_validated else "No",
            r.readiness_summary,
            r.recommendation,
            r.license_note,
        ]
        for r in bundle.readiness_rows
    ]


def build_app(
    *,
    settings: AppSettings | None = None,
    registry: ModelRegistry | None = None,
) -> gr.Blocks:
    """Construct the LaunderLab Gradio Blocks interface."""
    cfg_settings = settings or load_app_settings()
    reg = registry or load_model_registry()
    coordinator = ActiveJobCoordinator()

    initial_paths = resolve_storage_paths(
        data_root=cfg_settings.data_root,
        model_cache_dir=cfg_settings.model_cache_dir,
    )
    initial_startup = scan_startup_state(initial_paths, registry=reg)
    initial_sys = initial_startup.system
    initial_caps = evaluate_all_profiles(initial_sys, registry=reg)
    initial_cuda_check = run_cuda_smoke_check(initial_sys)
    initial_bundle = recommend_model_bundle(
        initial_sys, initial_caps, initial_startup.model_records, registry=reg
    )

    vae_profiles = reg.list_profiles(mode="vae_encode_decode")
    default_profile_id = vae_profiles[0].id if vae_profiles else reg.list_profiles()[0].id
    selectable_profiles = [
        p.id for p in reg.list_profiles() if not initial_caps[p.id].is_blocked
    ]

    initial_tab = (
        "setup"
        if (initial_startup.needs_first_run_setup or initial_startup.hardware_changed)
        else "create"
    )

    def _system_summary_md(sys_info: SystemCapabilities, paths: StoragePaths) -> str:
        gpu_line = (
            f"{sys_info.gpu_name} ({sys_info.gpu_compute_capability}, "
            f"VRAM {sys_info.vram_free_gb:.2f}/{sys_info.vram_total_gb:.2f} GB via {sys_info.vram_source})"
            if sys_info.cuda_available
            else "None detected (CPU-only mode)"
        )
        missing_pkgs = [k for k, v in sys_info.packages.items() if not v.get("installed")]
        pkg_line = "All required packages installed" if missing_pkgs == [] else f"Missing: {', '.join(missing_pkgs)}"
        return (
            f"### Local System Summary\n"
            f"- **OS:** `{sys_info.platform_str}`\n"
            f"- **Python / PyTorch:** `{sys_info.python_version}` / `{sys_info.pytorch_version}` (CUDA={sys_info.cuda_available}, CUDA={sys_info.cuda_version})\n"
            f"- **GPU:** {gpu_line}\n"
            f"- **System RAM / CPU:** {sys_info.ram_available_gb:.1f} / {sys_info.ram_total_gb:.1f} GB RAM | {sys_info.cpu_count} cores\n"
            f"- **Data Root / Model Cache:** `{paths.data_root}` | `{paths.model_cache_dir}`\n"
            f"- **Jobs Workspace:** `{sys_info.workspace_path}` (Writable={sys_info.workspace_writable}, Free={sys_info.disk_free_gb:.1f} GB)\n"
            f"- **Packages:** {pkg_line}"
        )

    def _capability_rows(
        caps: dict[str, CapabilityResult],
        records: dict[str, ModelCacheRecord],
    ) -> list[list[Any]]:
        rows: list[list[Any]] = []
        for prof in reg.list_profiles():
            cap = caps[prof.id]
            rec = records.get(prof.id)
            dr = cap.dry_run
            dr_text = (
                f"{'PASS' if dr.passed else 'SKIP' if dr.skipped else 'FAIL'}"
                f"{f' ({dr.peak_vram_gb} GB)' if dr.peak_vram_gb is not None else ''}"
                if dr
                else ("PASS" if rec and rec.runtime_validated else "Not run")
            )
            rows.append(
                [
                    prof.id,
                    prof.mode,
                    prof.model_id,
                    cap.status,
                    rec.status_label if rec else ("Cached" if cap.cached_locally else "Not cached"),
                    cap.recommended_device,
                    cap.recommended_dtype,
                    cap.recommended_batch_size,
                    "; ".join(cap.restrictions) if cap.restrictions else "None",
                    dr_text,
                    cap.reason,
                ]
            )
        return rows

    def _job_history_rows(cur_settings: AppSettings) -> list[list[Any]]:
        mgr = JobManager(settings=cur_settings, registry=reg)
        rows = []
        for item in mgr.list_jobs():
            lock_str = (
                "Active lock"
                if item.get("lock_alive")
                else ("Stale lock" if item.get("locked") else "Unlocked")
            )
            rows.append(
                [
                    item["job_id"],
                    item["state"],
                    item["profile"],
                    item["mode"],
                    item["strength"],
                    item["completed"],
                    item["failed"],
                    item["total"],
                    lock_str,
                    item["updated_at"],
                    item["job_dir"],
                ]
            )
        return rows

    with gr.Blocks(
        title="LaunderLab — Local Forensic Laundering Dataset Generator",
        analytics_enabled=False,
    ) as demo:
        settings_state = gr.State(cfg_settings.to_dict())
        system_state = gr.State(initial_sys)
        caps_state = gr.State(initial_caps)
        model_records_state = gr.State(initial_startup.model_records)
        current_job_dir_state = gr.State("")

        gr.Markdown(
            f"# LaunderLab v{__version__}\n"
            "Local-only, hardware-aware Stable Diffusion dataset generator for forensic laundering detection research. "
            "All images, models, manifests, and job state persist locally on `127.0.0.1`."
        )
        startup_banner_md = gr.Markdown(value=_render_startup_banner_md(initial_startup))

        with gr.Tabs(selected=initial_tab) as main_tabs:
            # TAB 0: SETUP & MODELS
            with gr.Tab("Setup & Models", id="setup"):
                gr.Markdown("### First-Run Setup Wizard & Model Cache Manager")
                setup_summary_md = gr.Markdown(
                    value=_render_bundle_md(
                        initial_sys, initial_cuda_check, initial_bundle, initial_paths
                    )
                )
                with gr.Row():
                    setup_data_root_tb = gr.Textbox(
                        label="Persistent Data Directory",
                        value=str(initial_paths.data_root),
                    )
                    setup_cache_dir_tb = gr.Textbox(
                        label="Model Cache Directory",
                        value=str(initial_paths.model_cache_dir),
                    )
                    setup_rescan_btn = gr.Button("Rescan Hardware & Cache", variant="secondary")

                setup_readiness_df = gr.Dataframe(
                    headers=[
                        "Profile",
                        "Model ID",
                        "Approx GB",
                        "Disk GB",
                        "Hardware Status",
                        "Downloaded",
                        "Cached",
                        "Loadable",
                        "Runtime-Validated",
                        "Readiness",
                        "Recommendation",
                        "Licence",
                    ],
                    value=_readiness_table_rows(initial_bundle),
                    interactive=False,
                    wrap=True,
                )

                with gr.Row():
                    setup_bundle_radio = gr.Radio(
                        label="Setup Mode",
                        choices=[
                            ("Download recommended models", "recommended"),
                            ("Customize selection", "custom"),
                            ("Skip model download", "skip"),
                        ],
                        value="recommended",
                    )
                    setup_custom_cbg = gr.CheckboxGroup(
                        label="Selected Model Profiles (non-blocked)",
                        choices=selectable_profiles,
                        value=initial_bundle.recommended_profiles,
                        interactive=True,
                    )

                setup_license_cb = gr.Checkbox(
                    label="I accept the upstream Stable Diffusion model licences for the selected models.",
                    value=False,
                )
                with gr.Row():
                    setup_apply_btn = gr.Button(
                        "Download & Validate Selected Models", variant="primary"
                    )
                    setup_validate_only_btn = gr.Button(
                        "Validate Already-Cached Models Only", variant="secondary"
                    )
                    setup_skip_btn = gr.Button("Skip Model Download & Save Setup", variant="secondary")
                    setup_remove_dd = gr.Dropdown(
                        label="Remove Cached Model",
                        choices=[p.id for p in reg.list_profiles()],
                        value=default_profile_id,
                    )
                    setup_remove_btn = gr.Button("Delete Selected Cache", variant="stop")

                setup_status_tb = gr.Textbox(
                    label="Setup & Model Validation Log",
                    lines=5,
                    interactive=False,
                    value="Ready. Review recommended models or skip to enter limited mode.",
                )

            # TAB 1: CREATE DATASET
            with gr.Tab("Create dataset", id="create"):  # noqa: SIM117
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("### 1. Input Dataset")
                        zip_upload = gr.File(
                            label="Upload Input Dataset ZIP",
                            file_types=[".zip"],
                            type="filepath",
                        )
                        with gr.Row():
                            validate_btn = gr.Button("Validate ZIP", variant="secondary")
                            estimate_btn = gr.Button("Estimate Runtime & Disk", variant="secondary")
                        validation_box = gr.Textbox(
                            label="Validation & Estimation Report",
                            lines=7,
                            interactive=False,
                            value="Upload a ZIP archive and click 'Validate ZIP' to inspect files, dimensions, and disk requirements.",
                        )

                        gr.Markdown("### 2. Model & Laundering Configuration")
                        mode_dd = gr.Dropdown(
                            label="Processing Mode",
                            choices=[
                                ("VAE encode-decode (exact s = 0.00)", "vae_encode_decode"),
                                ("Empty-prompt Img2Img (s > 0.00)", "img2img"),
                            ],
                            value="vae_encode_decode",
                        )
                        profile_dd = gr.Dropdown(
                            label="Model Profile",
                            choices=_format_profile_choices(
                                vae_profiles, initial_caps, initial_startup.model_records
                            ),
                            value=default_profile_id,
                        )
                        capability_html = gr.HTML(
                            value=_render_capability_card_html(
                                reg.get(default_profile_id),
                                initial_caps[default_profile_id],
                                vae_profiles,
                                initial_caps,
                                initial_startup.model_records,
                            )
                        )

                        with gr.Row():
                            strength_preset_dd = gr.Dropdown(
                                label="Strength Preset",
                                choices=["0.00", "0.05", "0.10", "0.20", "0.30", "0.50", "Custom"],
                                value="0.00",
                                interactive=False,
                            )
                            strength_num = gr.Number(
                                label="Strength (s)",
                                value=0.0,
                                minimum=0.0,
                                maximum=1.0,
                                step=0.01,
                                interactive=False,
                            )
                            semantic_label_tb = gr.Textbox(
                                label="Semantic Class",
                                value="laundered_s0",
                                interactive=False,
                            )

                        with gr.Row():
                            steps_num = gr.Number(
                                label="Inference Steps (img2img)",
                                value=20,
                                minimum=1,
                                maximum=200,
                                precision=0,
                                interactive=False,
                            )
                            scheduler_dd = gr.Dropdown(
                                label="Scheduler (img2img)",
                                choices=[
                                    "DDIMScheduler",
                                    "EulerDiscreteScheduler",
                                    "DPMSolverMultistepScheduler",
                                    "PNDMScheduler",
                                ],
                                value="DDIMScheduler",
                                interactive=False,
                            )
                            latent_mode_dd = gr.Dropdown(
                                label="VAE Latent Mode",
                                choices=[
                                    ("mean (deterministic, recommended)", "mean"),
                                    ("sample (stochastic)", "sample"),
                                ],
                                value="mean",
                                interactive=True,
                            )

                        with gr.Row():
                            seed_policy_dd = gr.Dropdown(
                                label="Seed Policy",
                                choices=["derived", "fixed"],
                                value="derived",
                            )
                            job_seed_num = gr.Number(
                                label="Job Seed",
                                value=12345,
                                precision=0,
                            )
                            output_fmt_dd = gr.Dropdown(
                                label="Output Format",
                                choices=["png", "jpg", "webp"],
                                value="png",
                            )
                            jpeg_quality_num = gr.Number(
                                label="Output JPEG/WEBP Quality",
                                value=95,
                                minimum=1,
                                maximum=100,
                                precision=0,
                            )

                        with gr.Accordion("Optional Post-Processing (Robustness Variants)", open=False):
                            pp_enabled_cb = gr.Checkbox(
                                label="Enable post-processing (preserves raw output separately)",
                                value=False,
                            )
                            with gr.Row():
                                pp_resize_num = gr.Number(
                                    label="Resize Scale (e.g. 0.5, leave empty for none)",
                                    value=None,
                                )
                                pp_interp_dd = gr.Dropdown(
                                    label="Resize Interpolation",
                                    choices=["lanczos", "bilinear", "bicubic", "nearest"],
                                    value="lanczos",
                                )
                                pp_jpeg_num = gr.Number(
                                    label="JPEG Recompression Quality (e.g. 80)",
                                    value=None,
                                )
                            with gr.Row():
                                pp_blur_num = gr.Number(
                                    label="Gaussian Blur Radius (optional)",
                                    value=None,
                                )
                                pp_fmt_dd = gr.Dropdown(
                                    label="Post-Processed Format (optional)",
                                    choices=["same", "png", "jpg", "webp"],
                                    value="same",
                                )

                        auto_defaults_tb = gr.Textbox(
                            label="Automatic Hardware-Safe Defaults",
                            value=(
                                f"Device={initial_caps[default_profile_id].recommended_device} | "
                                f"Dtype={initial_caps[default_profile_id].recommended_dtype} | "
                                f"Batch={initial_caps[default_profile_id].recommended_batch_size} | "
                                f"CPU Offload={initial_caps[default_profile_id].use_cpu_offload}"
                            ),
                            interactive=False,
                        )

                        with gr.Accordion("Advanced Settings & Overrides", open=False):
                            gr.Markdown(
                                "> **Warning:** Overriding hardware-safe defaults may trigger CUDA out-of-memory errors."
                            )
                            with gr.Row():
                                image_policy_dd = gr.Dropdown(
                                    label="Image Size Policy",
                                    choices=[
                                        ("pad_to_multiple_of_8 (recommended)", "pad_to_multiple_of_8"),
                                        ("center_crop", "center_crop"),
                                        ("resize", "resize"),
                                    ],
                                    value="pad_to_multiple_of_8",
                                )
                                device_override_dd = gr.Dropdown(
                                    label="Device Override",
                                    choices=["auto", "cuda", "cpu"],
                                    value="auto",
                                )
                                dtype_override_dd = gr.Dropdown(
                                    label="Dtype Override",
                                    choices=["auto", "float16", "bfloat16", "float32"],
                                    value="auto",
                                )
                            with gr.Row():
                                batch_override_num = gr.Number(
                                    label="Batch Size",
                                    value=1,
                                    minimum=1,
                                    maximum=8,
                                    precision=0,
                                )
                                offload_override_dd = gr.Dropdown(
                                    label="CPU Offload",
                                    choices=["auto", "enabled", "disabled"],
                                    value="auto",
                                )
                                vae_slicing_cb = gr.Checkbox(label="Enable VAE Slicing", value=True)
                                attn_slicing_cb = gr.Checkbox(label="Enable Attention Slicing", value=True)
                            with gr.Row():
                                diag_export_cb = gr.Checkbox(
                                    label="Export diagnostic difference maps separately",
                                    value=False,
                                )
                                risky_override_cb = gr.Checkbox(
                                    label="Allow risky override (acknowledges OOM risk)",
                                    value=False,
                                )

                    with gr.Column(scale=5):
                        gr.Markdown("### 3. Confirmation & Execution")
                        confirm_cb = gr.Checkbox(
                            label="I have reviewed the validation report and hardware capability status and confirm starting this local job.",
                            value=False,
                        )
                        with gr.Row():
                            start_btn = gr.Button(
                                "Start Job",
                                variant="primary",
                                interactive=not initial_caps[default_profile_id].is_blocked,
                            )
                            pause_btn = gr.Button("Pause", variant="secondary")
                            resume_btn = gr.Button("Resume", variant="secondary")
                            cancel_btn = gr.Button("Cancel", variant="stop")

                        action_status_tb = gr.Textbox(
                            label="Job Status / Messages",
                            lines=2,
                            interactive=False,
                            value="Ready.",
                        )
                        progress_html = gr.HTML(
                            value=_render_progress_html(0, 0, "idle", None, 0.0, None)
                        )
                        with gr.Row():
                            cnt_completed = gr.Number(label="Completed", value=0, interactive=False, precision=0)
                            cnt_failed = gr.Number(label="Failed", value=0, interactive=False, precision=0)
                            cnt_skipped = gr.Number(label="Skipped/Corrupted", value=0, interactive=False, precision=0)
                            cnt_remaining = gr.Number(label="Remaining", value=0, interactive=False, precision=0)

                        gr.Markdown("### 4. Live Preview & Diagnostic Difference")
                        with gr.Row():
                            preview_orig = gr.Image(label="Original", type="filepath", height=220)
                            preview_laun = gr.Image(label="Laundered", type="filepath", height=220)
                            preview_diff = gr.Image(
                                label="Amplified Diff Map (|orig-laun| x8)",
                                type="filepath",
                                height=220,
                            )
                        preview_meta_tb = gr.Textbox(
                            label="Preview Metadata & Timing",
                            lines=3,
                            interactive=False,
                        )

                        gr.Markdown("### 5. Outputs & Logs")
                        with gr.Row():
                            download_zip_btn = gr.DownloadButton(
                                label="Download laundered_dataset.zip",
                                visible=False,
                            )
                            download_manifest_btn = gr.DownloadButton(
                                label="Download manifest.csv",
                                visible=False,
                            )
                        log_box = gr.Textbox(
                            label="Processing Log",
                            lines=10,
                            interactive=False,
                        )

            # TAB 2: SYSTEM CHECK
            with gr.Tab("System check", id="system"):
                gr.Markdown("### Hardware Preflight & Model Capability Matrix")
                with gr.Row():
                    refresh_sys_btn = gr.Button("Refresh System Check", variant="primary")
                    dry_run_profile_dd = gr.Dropdown(
                        label="Dry-Run Target Profile",
                        choices=[p.id for p in reg.list_profiles()],
                        value=default_profile_id,
                    )
                    dry_run_download_cb = gr.Checkbox(
                        label="Allow weight download for dry-run",
                        value=False,
                    )
                    run_dry_run_btn = gr.Button("Run Safe Dry-Run", variant="secondary")

                system_md = gr.Markdown(value=_system_summary_md(initial_sys, initial_paths))
                dry_run_tb = gr.Textbox(label="Dry-Run Result", lines=3, interactive=False)
                capability_df = gr.Dataframe(
                    headers=[
                        "Profile ID",
                        "Mode",
                        "Model ID",
                        "Hardware Status",
                        "Readiness",
                        "Device",
                        "Dtype",
                        "Batch",
                        "Restrictions",
                        "Dry-Run",
                        "Reason",
                    ],
                    value=_capability_rows(initial_caps, initial_startup.model_records),
                    interactive=False,
                    wrap=True,
                )

            # TAB 3: JOB HISTORY
            with gr.Tab("Job history", id="history"):
                gr.Markdown("### Persistent Local Jobs")
                refresh_jobs_btn = gr.Button("Refresh Job List", variant="secondary")
                jobs_df = gr.Dataframe(
                    headers=[
                        "Job ID",
                        "State",
                        "Profile",
                        "Mode",
                        "Strength",
                        "Completed",
                        "Failed",
                        "Total",
                        "Lock",
                        "Updated At",
                        "Job Directory",
                    ],
                    value=_job_history_rows(cfg_settings),
                    interactive=False,
                )
                with gr.Row():
                    selected_job_dir_tb = gr.Textbox(
                        label="Selected Job Directory",
                        placeholder="Paste or click a job row's directory path",
                    )
                with gr.Row():
                    hist_resume_btn = gr.Button("Resume Selected Job", variant="primary")
                    hist_retry_btn = gr.Button("Retry Failed Files", variant="secondary")
                    hist_package_btn = gr.Button("Package Output ZIP", variant="secondary")
                    hist_recover_lock_btn = gr.Button("Recover Stale Lock", variant="secondary")
                    hist_delete_btn = gr.Button("Delete Selected Job", variant="stop")
                hist_status_tb = gr.Textbox(label="Job Action Output", lines=3, interactive=False)
                with gr.Row():
                    hist_download_zip = gr.DownloadButton(label="Download Job ZIP", visible=False)
                    hist_download_manifest = gr.DownloadButton(label="Download Job Manifest", visible=False)

            # TAB 4: SETTINGS
            with gr.Tab("Settings", id="settings"):
                gr.Markdown("### Persistent Workspace & Safety Settings")
                with gr.Row():
                    set_data_root_tb = gr.Textbox(
                        label="Persistent Data Root",
                        value=cfg_settings.data_root,
                    )
                    set_cache_dir_tb = gr.Textbox(
                        label="Model Cache Directory",
                        value=cfg_settings.model_cache_dir,
                    )
                    set_workspace_tb = gr.Textbox(
                        label="Jobs Directory",
                        value=cfg_settings.workspace_dir,
                    )
                with gr.Row():
                    set_max_zip_num = gr.Number(label="Max Input ZIP Size (MB)", value=cfg_settings.max_archive_size_mb, precision=0)
                    set_max_ext_num = gr.Number(label="Max Extracted Size (MB)", value=cfg_settings.max_extracted_size_mb, precision=0)
                    set_max_px_num = gr.Number(label="Max Image Pixels", value=cfg_settings.max_image_pixels, precision=0)
                with gr.Row():
                    set_retention_num = gr.Number(label="Temp Retention Hours", value=cfg_settings.temp_retention_hours, precision=0)
                    set_port_num = gr.Number(label="Default Local Port (127.0.0.1)", value=cfg_settings.default_port, precision=0)
                    set_risky_cb = gr.Checkbox(label="Allow advanced risky overrides", value=cfg_settings.allow_risky_overrides)
                with gr.Row():
                    save_settings_btn = gr.Button("Save Settings", variant="primary")
                    clean_tmp_btn = gr.Button("Clean Temp Files", variant="secondary")
                settings_status_tb = gr.Textbox(label="Settings Status", interactive=False)

                gr.Markdown(
                    "### Model Management & Destructive Reset\n"
                    "- Use the **Setup & Models** tab to download, validate, or delete cached models.\n"
                    "- Closing LaunderLab preserves all models, jobs, manifests, outputs, and `setup.json`."
                )
                with gr.Accordion("Reset Application Data (Destructive)", open=False):
                    gr.Markdown(
                        "> **Warning:** Resetting deletes saved jobs, generated outputs, logs, setup settings, "
                        "and optionally downloaded models. This cannot be undone."
                    )
                    reset_keep_models_cb = gr.Checkbox(
                        label="Keep downloaded Hugging Face models",
                        value=False,
                    )
                    reset_confirm_tb = gr.Textbox(
                        label="Type DELETE to confirm reset",
                        placeholder="DELETE",
                    )
                    reset_app_btn = gr.Button("Reset Application Data", variant="stop")
                    reset_status_tb = gr.Textbox(label="Reset Status", interactive=False)

            # TAB 5: ABOUT
            with gr.Tab("About", id="about"):
                gr.Markdown(
                    """
### About LaunderLab

**LaunderLab** is a local-only research tool for generating reproducible Stable Diffusion-laundered datasets for forensic detection studies.

#### Laundering Semantics
- **`laundered_s0` (`s = 0.00`, VAE encode-decode mode):** Passes the image strictly through `image -> VAE encoder -> latent mean -> VAE decoder -> output` without running any text encoder, U-Net denoiser, scheduler, or prompt.
- **`laundered_low` (`0.01–0.10`, empty-prompt img2img):** Low-strength image-to-image denoising with empty prompt `""`.
- **`laundered_medium` (`0.11–0.20`, empty-prompt img2img):** Moderate / held-out laundering strength.
- **`edited_stress` (`0.21–0.50`) & `high_strength` (`> 0.50`):** Stronger image modifications reported separately from clean laundering.

#### Persistent Storage & Reproducibility
- All jobs, manifests, outputs, logs, and `setup.json` are stored persistently outside the virtualenv (`~/.local/share/launderlab` on Linux by default).
- Every source image receives a stable `parent_id` (`fam_<sha256[:16]>`). Split datasets strictly by `parent_id` to prevent train/test family leakage.
- Binds strictly to `127.0.0.1` by default with analytics disabled and zero image uploads.
                    """
                )

        # ---- Setup & Model Manager handlers ----

        def _refresh_all_views(
            data_root_str: str,
            cache_dir_str: str,
            mode: str,
            profile_id: str,
        ):
            paths = resolve_storage_paths(
                data_root=data_root_str or None,
                model_cache_dir=cache_dir_str or None,
            )
            startup = scan_startup_state(paths, registry=reg)
            sys_info = startup.system
            caps = evaluate_all_profiles(sys_info, registry=reg)
            cuda_chk = run_cuda_smoke_check(sys_info)
            bundle = recommend_model_bundle(
                sys_info, caps, startup.model_records, registry=reg
            )
            mode_profiles = reg.list_profiles(mode=mode)
            target_pid = profile_id if profile_id in {p.id for p in mode_profiles} else mode_profiles[0].id
            return (
                sys_info,
                caps,
                startup.model_records,
                _render_startup_banner_md(startup),
                _render_bundle_md(sys_info, cuda_chk, bundle, paths),
                _readiness_table_rows(bundle),
                gr.update(
                    choices=[p.id for p in reg.list_profiles() if not caps[p.id].is_blocked],
                    value=bundle.recommended_profiles,
                ),
                _system_summary_md(sys_info, paths),
                _capability_rows(caps, startup.model_records),
                gr.update(
                    choices=_format_profile_choices(mode_profiles, caps, startup.model_records),
                    value=target_pid,
                ),
                _render_capability_card_html(
                    reg.get(target_pid),
                    caps[target_pid],
                    mode_profiles,
                    caps,
                    startup.model_records,
                ),
            )

        setup_rescan_btn.click(
            fn=_refresh_all_views,
            inputs=[setup_data_root_tb, setup_cache_dir_tb, mode_dd, profile_dd],
            outputs=[
                system_state,
                caps_state,
                model_records_state,
                startup_banner_md,
                setup_summary_md,
                setup_readiness_df,
                setup_custom_cbg,
                system_md,
                capability_df,
                profile_dd,
                capability_html,
            ],
        )

        def _on_setup_bundle_radio(choice: str, sys_info: SystemCapabilities, caps: dict[str, CapabilityResult], records: dict[str, ModelCacheRecord]):
            bundle = recommend_model_bundle(sys_info, caps, records, registry=reg)
            if choice == "recommended":
                return gr.update(value=bundle.recommended_profiles, interactive=False)
            if choice == "skip":
                return gr.update(value=[], interactive=False)
            return gr.update(interactive=True)

        setup_bundle_radio.change(
            fn=_on_setup_bundle_radio,
            inputs=[setup_bundle_radio, system_state, caps_state, model_records_state],
            outputs=[setup_custom_cbg],
        )

        def _run_setup_action(
            bundle_choice: str,
            custom_selected: list[str],
            data_root_str: str,
            cache_dir_str: str,
            accepted: bool,
            do_download: bool,
            do_validate: bool,
            mode: str,
            profile_id: str,
            cur_settings_dict: dict[str, Any],
        ):
            try:
                logs: list[str] = []
                res = execute_setup_wizard(
                    bundle_choice=bundle_choice,
                    custom_profiles=custom_selected,
                    data_root=data_root_str or None,
                    model_cache_dir=cache_dir_str or None,
                    accept_licenses=accepted,
                    run_downloads=do_download,
                    run_validation=do_validate,
                    registry=reg,
                    progress_callback=lambda pid, m: logs.append(f"[{pid}] {m}"),
                )
                if res.errors:
                    for err in res.errors:
                        logs.append(f"ERROR [{err['profile']}/{err['stage']}]: {err['error']}")
                else:
                    logs.append(
                        f"Setup saved to {res.setup_state.data_root}/setup.json "
                        f"(validated={res.setup_state.validated_profiles})."
                    )
                new_settings = load_app_settings().to_dict()
            except LaunderLabError as exc:
                logs = [f"Setup stopped: {exc.user_message}"]
                new_settings = cur_settings_dict
            except Exception as exc:
                logs = [f"Setup failed: {exc}"]
                new_settings = cur_settings_dict

            refreshed = _refresh_all_views(data_root_str, cache_dir_str, mode, profile_id)
            return (*refreshed, new_settings, "\n".join(logs))

        setup_apply_btn.click(
            fn=lambda b, c, d, mc, lic, m, p, s: _run_setup_action(b, c, d, mc, lic, True, True, m, p, s),
            inputs=[
                setup_bundle_radio,
                setup_custom_cbg,
                setup_data_root_tb,
                setup_cache_dir_tb,
                setup_license_cb,
                mode_dd,
                profile_dd,
                settings_state,
            ],
            outputs=[
                system_state,
                caps_state,
                model_records_state,
                startup_banner_md,
                setup_summary_md,
                setup_readiness_df,
                setup_custom_cbg,
                system_md,
                capability_df,
                profile_dd,
                capability_html,
                settings_state,
                setup_status_tb,
            ],
        )

        setup_validate_only_btn.click(
            fn=lambda c, d, mc, m, p, s: _run_setup_action("custom", c, d, mc, True, False, True, m, p, s),
            inputs=[
                setup_custom_cbg,
                setup_data_root_tb,
                setup_cache_dir_tb,
                mode_dd,
                profile_dd,
                settings_state,
            ],
            outputs=[
                system_state,
                caps_state,
                model_records_state,
                startup_banner_md,
                setup_summary_md,
                setup_readiness_df,
                setup_custom_cbg,
                system_md,
                capability_df,
                profile_dd,
                capability_html,
                settings_state,
                setup_status_tb,
            ],
        )

        setup_skip_btn.click(
            fn=lambda d, mc, m, p, s: _run_setup_action("skip", [], d, mc, False, False, False, m, p, s),
            inputs=[
                setup_data_root_tb,
                setup_cache_dir_tb,
                mode_dd,
                profile_dd,
                settings_state,
            ],
            outputs=[
                system_state,
                caps_state,
                model_records_state,
                startup_banner_md,
                setup_summary_md,
                setup_readiness_df,
                setup_custom_cbg,
                system_md,
                capability_df,
                profile_dd,
                capability_html,
                settings_state,
                setup_status_tb,
            ],
        )

        def _delete_cached_model_ui(
            target_pid: str,
            data_root_str: str,
            cache_dir_str: str,
            mode: str,
            profile_id: str,
        ):
            paths = resolve_storage_paths(
                data_root=data_root_str or None, model_cache_dir=cache_dir_str or None
            )
            try:
                _removed, msg = delete_cached_model(
                    reg.get(target_pid),
                    model_cache_dir=paths.model_cache_dir,
                    state_path=paths.model_state_path,
                    models_dir=paths.models_dir,
                )
            except LaunderLabError as exc:
                msg = exc.user_message
            refreshed = _refresh_all_views(data_root_str, cache_dir_str, mode, profile_id)
            return (*refreshed, msg)

        setup_remove_btn.click(
            fn=_delete_cached_model_ui,
            inputs=[setup_remove_dd, setup_data_root_tb, setup_cache_dir_tb, mode_dd, profile_dd],
            outputs=[
                system_state,
                caps_state,
                model_records_state,
                startup_banner_md,
                setup_summary_md,
                setup_readiness_df,
                setup_custom_cbg,
                system_md,
                capability_df,
                profile_dd,
                capability_html,
                setup_status_tb,
            ],
        )

        # ---- Create dataset event handlers ----

        def _on_mode_change(
            mode: str,
            caps: dict[str, CapabilityResult],
            records: dict[str, ModelCacheRecord],
        ):
            mode_profiles = reg.list_profiles(mode=mode)
            choices = _format_profile_choices(mode_profiles, caps, records)
            first_id = mode_profiles[0].id
            first_prof = reg.get(first_id)
            cap = caps[first_id]
            card = _render_capability_card_html(first_prof, cap, mode_profiles, caps, records)
            defaults = (
                f"Device={cap.recommended_device} | Dtype={cap.recommended_dtype} | "
                f"Batch={cap.recommended_batch_size} | CPU Offload={cap.use_cpu_offload}"
            )
            if mode == "vae_encode_decode":
                return (
                    gr.update(choices=choices, value=first_id),
                    card,
                    gr.update(value="0.00", interactive=False),
                    gr.update(value=0.0, interactive=False),
                    "laundered_s0",
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                    gr.update(interactive=True),
                    defaults,
                    gr.update(interactive=not cap.is_blocked),
                )
            return (
                gr.update(choices=choices, value=first_id),
                card,
                gr.update(value="0.10", interactive=True),
                gr.update(value=0.10, interactive=True),
                classify_strength_band("img2img", 0.10),
                gr.update(interactive=True),
                gr.update(value=first_prof.default_scheduler or "DDIMScheduler", interactive=True),
                gr.update(interactive=False),
                defaults,
                gr.update(interactive=not cap.is_blocked),
            )

        mode_dd.change(
            fn=_on_mode_change,
            inputs=[mode_dd, caps_state, model_records_state],
            outputs=[
                profile_dd,
                capability_html,
                strength_preset_dd,
                strength_num,
                semantic_label_tb,
                steps_num,
                scheduler_dd,
                latent_mode_dd,
                auto_defaults_tb,
                start_btn,
            ],
        )

        def _on_profile_change(
            profile_id: str,
            mode: str,
            caps: dict[str, CapabilityResult],
            records: dict[str, ModelCacheRecord],
        ):
            prof = reg.get(profile_id)
            cap = caps[profile_id]
            mode_profiles = reg.list_profiles(mode=mode)
            card = _render_capability_card_html(prof, cap, mode_profiles, caps, records)
            defaults = (
                f"Device={cap.recommended_device} | Dtype={cap.recommended_dtype} | "
                f"Batch={cap.recommended_batch_size} | CPU Offload={cap.use_cpu_offload}"
            )
            sched_val = prof.default_scheduler or "DDIMScheduler"
            return card, defaults, gr.update(value=sched_val), gr.update(interactive=not cap.is_blocked)

        profile_dd.change(
            fn=_on_profile_change,
            inputs=[profile_dd, mode_dd, caps_state, model_records_state],
            outputs=[capability_html, auto_defaults_tb, scheduler_dd, start_btn],
        )

        def _on_strength_preset_change(preset: str, mode: str):
            if mode == "vae_encode_decode":
                return 0.0, "laundered_s0"
            if preset == "Custom":
                return gr.update(), gr.update()
            val = float(preset)
            if val == 0.0:
                return 0.0, "Use VAE encode-decode mode for s = 0.00"
            return val, classify_strength_band(mode, val)

        strength_preset_dd.change(
            fn=_on_strength_preset_change,
            inputs=[strength_preset_dd, mode_dd],
            outputs=[strength_num, semantic_label_tb],
        )

        def _on_strength_num_change(val: float | None, mode: str):
            if mode == "vae_encode_decode":
                return "laundered_s0"
            if val is None:
                return "invalid"
            if abs(float(val)) < 1e-9:
                return "ERROR: Strength 0.00 requires VAE encode-decode mode"
            return classify_strength_band(mode, float(val))

        strength_num.change(
            fn=_on_strength_num_change,
            inputs=[strength_num, mode_dd],
            outputs=[semantic_label_tb],
        )

        def _build_job_config_from_ui(
            zip_path: str | None,
            out_dir: str,
            mode: str,
            profile_id: str,
            strength: float | None,
            steps: float | None,
            scheduler: str,
            latent_mode: str,
            seed_policy: str,
            job_seed: float | None,
            out_fmt: str,
            jpeg_q: float | None,
            pp_enabled: bool,
            pp_resize: float | None,
            pp_interp: str,
            pp_jpeg: float | None,
            pp_blur: float | None,
            pp_fmt: str,
            image_policy: str,
            device_ov: str,
            dtype_ov: str,
            batch_ov: float | None,
            offload_ov: str,
            vae_slicing: bool,
            attn_slicing: bool,
            diag_export: bool,
            risky_ov: bool,
        ) -> JobConfig:
            if not zip_path:
                raise LaunderLabError("Please upload an input dataset ZIP first.")
            offload_val: bool | None = None
            if offload_ov == "enabled":
                offload_val = True
            elif offload_ov == "disabled":
                offload_val = False
            pp_cfg = PostprocessConfig(
                enabled=bool(pp_enabled),
                resize_scale=float(pp_resize) if pp_resize is not None else None,
                resize_interpolation=pp_interp,
                jpeg_quality=int(pp_jpeg) if pp_jpeg is not None else None,
                blur_radius=float(pp_blur) if pp_blur is not None else None,
                output_format=None if pp_fmt == "same" else pp_fmt,
            )
            return JobConfig(
                input_zip=str(zip_path),
                output_dir=out_dir,
                profile=profile_id,
                mode=mode,
                strength=float(strength if strength is not None else 0.0),
                inference_steps=int(steps if steps is not None else 20),
                scheduler=scheduler if mode == "img2img" else None,
                seed_policy=seed_policy,
                job_seed=int(job_seed if job_seed is not None else 12345),
                latent_mode=latent_mode,
                dtype=dtype_ov,
                device=device_ov,
                batch_size=int(batch_ov if batch_ov is not None else 1),
                image_policy=image_policy,
                output_format=out_fmt,
                jpeg_quality=int(jpeg_q) if jpeg_q is not None and out_fmt in {"jpg", "jpeg", "webp"} else None,
                postprocess=pp_cfg,
                resume=True,
                enable_cpu_offload=offload_val,
                enable_vae_slicing=bool(vae_slicing),
                enable_attention_slicing=bool(attn_slicing),
                allow_risky_override=bool(risky_ov),
                export_diagnostic_diff=bool(diag_export),
            )

        def _validate_or_estimate(
            zip_path: str | None,
            mode: str,
            profile_id: str,
            strength: float | None,
            steps: float | None,
            out_fmt: str,
            image_policy: str,
            cur_settings_dict: dict[str, Any],
            sys_info: SystemCapabilities,
            caps: dict[str, CapabilityResult],
            existing_job_dir: str,
        ):
            try:
                if not zip_path:
                    return "Please upload an input dataset ZIP first.", existing_job_dir
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                prof = reg.get(profile_id)
                cap = caps[profile_id]
                tmp_cfg = JobConfig(
                    input_zip=str(zip_path),
                    output_dir=str(mgr.workspace_root / "pending"),
                    profile=profile_id,
                    mode=mode,
                    strength=float(strength if strength is not None else 0.0),
                    inference_steps=int(steps if steps is not None else 20),
                    output_format=out_fmt,
                    image_policy=image_policy,
                )
                tmp_cfg.validate(registry=reg)

                from launderlab.jobs.manager import generate_job_id

                job_dir = mgr.workspace_root / generate_job_id()
                tmp_cfg.output_dir = str(job_dir)
                mgr.create_job(tmp_cfg, job_dir=job_dir, copy_input_zip=True)
                report, _ = mgr.validate_job(job_dir, system=sys_info)
                est_text = (
                    f"{report.summary_text()}\n\n"
                    f"Selected Profile: {prof.id} ({cap.status}) — {cap.reason}\n"
                    f"Job directory staged: {job_dir}"
                )
                return est_text, str(job_dir)
            except LaunderLabError as exc:
                return f"Validation error: {exc.user_message}", existing_job_dir
            except Exception as exc:
                return f"Validation failed: {exc}", existing_job_dir

        validate_btn.click(
            fn=_validate_or_estimate,
            inputs=[
                zip_upload,
                mode_dd,
                profile_dd,
                strength_num,
                steps_num,
                output_fmt_dd,
                image_policy_dd,
                settings_state,
                system_state,
                caps_state,
                current_job_dir_state,
            ],
            outputs=[validation_box, current_job_dir_state],
        )

        estimate_btn.click(
            fn=_validate_or_estimate,
            inputs=[
                zip_upload,
                mode_dd,
                profile_dd,
                strength_num,
                steps_num,
                output_fmt_dd,
                image_policy_dd,
                settings_state,
                system_state,
                caps_state,
                current_job_dir_state,
            ],
            outputs=[validation_box, current_job_dir_state],
        )

        def _start_job(
            confirmed: bool,
            zip_path: str | None,
            existing_job_dir: str,
            mode: str,
            profile_id: str,
            strength: float | None,
            steps: float | None,
            scheduler: str,
            latent_mode: str,
            seed_policy: str,
            job_seed: float | None,
            out_fmt: str,
            jpeg_q: float | None,
            pp_enabled: bool,
            pp_resize: float | None,
            pp_interp: str,
            pp_jpeg: float | None,
            pp_blur: float | None,
            pp_fmt: str,
            image_policy: str,
            device_ov: str,
            dtype_ov: str,
            batch_ov: float | None,
            offload_ov: str,
            vae_slicing: bool,
            attn_slicing: bool,
            diag_export: bool,
            risky_ov: bool,
            cur_settings_dict: dict[str, Any],
            sys_info: SystemCapabilities,
            caps: dict[str, CapabilityResult],
        ):
            try:
                if not confirmed:
                    return (
                        "Please check the confirmation checkbox after reviewing the validation report.",
                        existing_job_dir,
                        gr.update(),
                    )
                cap = caps[profile_id]
                if cap.is_blocked:
                    return (
                        f"Blocked profile '{profile_id}' cannot be started: {cap.reason}",
                        existing_job_dir,
                        gr.update(),
                    )

                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                from launderlab.jobs.manager import generate_job_id

                target_dir = Path(existing_job_dir) if existing_job_dir else (mgr.workspace_root / generate_job_id())
                cfg = _build_job_config_from_ui(
                    zip_path,
                    str(target_dir),
                    mode,
                    profile_id,
                    strength,
                    steps,
                    scheduler,
                    latent_mode,
                    seed_policy,
                    job_seed,
                    out_fmt,
                    jpeg_q,
                    pp_enabled,
                    pp_resize,
                    pp_interp,
                    pp_jpeg,
                    pp_blur,
                    pp_fmt,
                    image_policy,
                    device_ov,
                    dtype_ov,
                    batch_ov,
                    offload_ov,
                    vae_slicing,
                    attn_slicing,
                    diag_export,
                    risky_ov,
                )
                cfg.validate(registry=reg)

                val_text: Any
                if not (target_dir / "input_manifest.csv").is_file():
                    mgr.create_job(cfg, job_dir=target_dir, copy_input_zip=True)
                    report, _ = mgr.validate_job(target_dir, system=sys_info)
                    val_text = report.summary_text()
                else:
                    from launderlab.config import save_job_config

                    save_job_config(cfg, target_dir / "job_config.yaml")
                    val_text = gr.update()

                coordinator.start_background(
                    manager=mgr,
                    job_dir=target_dir,
                    system=sys_info,
                    capability=cap,
                )
                return f"Started job in {target_dir.name}", str(target_dir), val_text
            except LaunderLabError as exc:
                return f"Cannot start job: {exc.user_message}", existing_job_dir, gr.update()
            except Exception as exc:
                return f"Cannot start job: {exc}", existing_job_dir, gr.update()

        start_btn.click(
            fn=_start_job,
            inputs=[
                confirm_cb,
                zip_upload,
                current_job_dir_state,
                mode_dd,
                profile_dd,
                strength_num,
                steps_num,
                scheduler_dd,
                latent_mode_dd,
                seed_policy_dd,
                job_seed_num,
                output_fmt_dd,
                jpeg_quality_num,
                pp_enabled_cb,
                pp_resize_num,
                pp_interp_dd,
                pp_jpeg_num,
                pp_blur_num,
                pp_fmt_dd,
                image_policy_dd,
                device_override_dd,
                dtype_override_dd,
                batch_override_num,
                offload_override_dd,
                vae_slicing_cb,
                attn_slicing_cb,
                diag_export_cb,
                risky_override_cb,
                settings_state,
                system_state,
                caps_state,
            ],
            outputs=[action_status_tb, current_job_dir_state, validation_box],
        )

        def _resume_current_job(
            job_dir_str: str,
            profile_id: str,
            cur_settings_dict: dict[str, Any],
            sys_info: SystemCapabilities,
            caps: dict[str, CapabilityResult],
        ):
            if not job_dir_str:
                return "No job directory selected to resume."
            cap = caps[profile_id]
            if cap.is_blocked:
                return f"Blocked profile '{profile_id}' cannot be resumed: {cap.reason}"
            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                coordinator.start_background(
                    manager=mgr,
                    job_dir=Path(job_dir_str),
                    system=sys_info,
                    capability=cap,
                )
                return f"Resuming job {Path(job_dir_str).name}..."
            except LaunderLabError as exc:
                return exc.user_message

        pause_btn.click(fn=coordinator.request_pause, outputs=[action_status_tb])
        cancel_btn.click(fn=coordinator.request_cancel, outputs=[action_status_tb])
        resume_btn.click(
            fn=_resume_current_job,
            inputs=[current_job_dir_state, profile_dd, settings_state, system_state, caps_state],
            outputs=[action_status_tb],
        )

        poll_timer = gr.Timer(value=1.0, active=True)

        def _poll_job_status(job_dir_str: str):
            if not job_dir_str:
                return (gr.update(),) * 13
            job_dir = Path(job_dir_str)
            prog_path = job_dir / "progress.json"
            if not prog_path.is_file():
                return (gr.update(),) * 13
            progress = load_progress(prog_path)
            prog_html = _render_progress_html(
                progress.completed_count,
                progress.total_images,
                progress.state,
                progress.current_filename,
                progress.throughput_img_per_s,
                progress.eta_seconds,
            )
            log_text = _read_log_tail(job_dir / "logs" / "processing.log")
            prev = progress.last_preview or {}
            orig_p = prev.get("original_path") if prev.get("original_path") and Path(prev["original_path"]).is_file() else None
            laun_p = prev.get("laundered_path") if prev.get("laundered_path") and Path(prev["laundered_path"]).is_file() else None
            diff_p = prev.get("diff_path") if prev.get("diff_path") and Path(prev["diff_path"]).is_file() else None
            meta_txt = ""
            if prev:
                stats = prev.get("diff_stats", {})
                meta_txt = (
                    f"Sample: {prev.get('sample_id')} | Time: {prev.get('duration_s')}s | "
                    f"Input: {prev.get('input_dimensions')} -> Output: {prev.get('output_dimensions')}\n"
                    f"Difference stats: MAE={stats.get('mae')}, RMSE={stats.get('rmse')}, Max={stats.get('max_abs_diff')}"
                )

            zip_ready = bool(progress.final_zip_path and Path(progress.final_zip_path).is_file())
            manifest_path = job_dir / "manifest.csv"
            manifest_ready = manifest_path.is_file()
            status_msg = coordinator.last_error or (
                f"Job {progress.job_id}: {progress.state}"
                if not coordinator.is_running()
                else f"Running {progress.job_id}..."
            )

            return (
                status_msg,
                prog_html,
                progress.completed_count,
                progress.failed_count,
                progress.skipped_count,
                progress.remaining_count,
                orig_p,
                laun_p,
                diff_p,
                meta_txt,
                gr.update(value=progress.final_zip_path, visible=zip_ready),
                gr.update(value=str(manifest_path), visible=manifest_ready),
                log_text,
            )

        poll_timer.tick(
            fn=_poll_job_status,
            inputs=[current_job_dir_state],
            outputs=[
                action_status_tb,
                progress_html,
                cnt_completed,
                cnt_failed,
                cnt_skipped,
                cnt_remaining,
                preview_orig,
                preview_laun,
                preview_diff,
                preview_meta_tb,
                download_zip_btn,
                download_manifest_btn,
                log_box,
            ],
        )

        # ---- System Check Tab ----
        def _refresh_system_check(cur_settings_dict: dict[str, Any], mode: str, profile_id: str):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            paths = resolve_storage_paths(
                data_root=cur_settings.data_root,
                model_cache_dir=cur_settings.model_cache_dir,
            )
            sys_info = detect_system_capabilities(
                workspace_dir=cur_settings.workspace_dir,
                registry=reg,
                hub_cache_dir=paths.model_cache_dir,
            )
            records = refresh_model_cache_records(
                state_path=paths.model_state_path,
                model_cache_dir=paths.model_cache_dir,
                system=sys_info,
                registry=reg,
            )
            caps = evaluate_all_profiles(sys_info, registry=reg)
            mode_profiles = reg.list_profiles(mode=mode)
            target_id = profile_id if profile_id in {p.id for p in mode_profiles} else mode_profiles[0].id
            return (
                sys_info,
                caps,
                records,
                _system_summary_md(sys_info, paths),
                _capability_rows(caps, records),
                gr.update(choices=_format_profile_choices(mode_profiles, caps, records), value=target_id),
                _render_capability_card_html(reg.get(target_id), caps[target_id], mode_profiles, caps, records),
            )

        refresh_sys_btn.click(
            fn=_refresh_system_check,
            inputs=[settings_state, mode_dd, profile_dd],
            outputs=[
                system_state,
                caps_state,
                model_records_state,
                system_md,
                capability_df,
                profile_dd,
                capability_html,
            ],
        )

        def _run_dry_run_ui(
            target_profile_id: str,
            allow_dl: bool,
            cur_settings_dict: dict[str, Any],
            sys_info: SystemCapabilities,
            caps: dict[str, CapabilityResult],
            records: dict[str, ModelCacheRecord],
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            paths = resolve_storage_paths(
                data_root=cur_settings.data_root,
                model_cache_dir=cur_settings.model_cache_dir,
            )
            prof = reg.get(target_profile_id)
            dr = run_profile_dry_run(
                prof,
                sys_info,
                allow_download=allow_dl,
                cache_dir=paths.model_cache_dir,
            )
            updated_caps = dict(caps)
            updated_caps[target_profile_id] = evaluate_profile_capability(prof, sys_info, dry_run=dr)
            updated_records = dict(records)
            if dr.passed:
                updated_records[target_profile_id] = validate_downloaded_profile(
                    prof,
                    sys_info,
                    updated_caps[target_profile_id],
                    model_cache_dir=paths.model_cache_dir,
                    state_path=paths.model_state_path,
                )
            msg = (
                f"Dry-run for {target_profile_id}: passed={dr.passed}, skipped={dr.skipped}, "
                f"device={dr.device}, dtype={dr.dtype}, peak_vram={dr.peak_vram_gb} GB, "
                f"time={dr.duration_s}s\nReason: {dr.reason}"
            )
            return updated_caps, updated_records, msg, _capability_rows(updated_caps, updated_records)

        run_dry_run_btn.click(
            fn=_run_dry_run_ui,
            inputs=[
                dry_run_profile_dd,
                dry_run_download_cb,
                settings_state,
                system_state,
                caps_state,
                model_records_state,
            ],
            outputs=[caps_state, model_records_state, dry_run_tb, capability_df],
        )

        # ---- Job History Tab ----
        def _refresh_jobs(cur_settings_dict: dict[str, Any]):
            return _job_history_rows(AppSettings.from_dict(cur_settings_dict))

        refresh_jobs_btn.click(fn=_refresh_jobs, inputs=[settings_state], outputs=[jobs_df])

        def _on_select_job_row(evt: gr.SelectData, rows):
            try:
                row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                if hasattr(rows, "iloc"):
                    return str(rows.iloc[row_idx, -1])
                return str(rows[row_idx][-1])
            except Exception:
                return ""

        jobs_df.select(fn=_on_select_job_row, inputs=[jobs_df], outputs=[selected_job_dir_tb])

        def _hist_resume(
            job_dir_str: str,
            retry_only: bool,
            cur_settings_dict: dict[str, Any],
            sys_info: SystemCapabilities,
            caps: dict[str, CapabilityResult],
        ):
            if not job_dir_str:
                return "Select or paste a job directory first.", gr.update(), gr.update()
            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                from launderlab.config import load_job_config

                jdir = Path(job_dir_str).expanduser().resolve()
                cfg = load_job_config(jdir / "job_config.yaml", registry=reg)
                cap = caps[cfg.profile]
                if cap.is_blocked:
                    return f"Profile '{cfg.profile}' is blocked on current hardware: {cap.reason}", gr.update(), gr.update()
                coordinator.start_background(
                    manager=mgr,
                    job_dir=jdir,
                    system=sys_info,
                    capability=cap,
                    retry_failed_only=retry_only,
                )
                return (
                    f"Started background resume for {jdir.name}. Switch to 'Create dataset' or refresh shortly.",
                    str(jdir),
                    gr.update(),
                )
            except LaunderLabError as exc:
                return exc.user_message, gr.update(), gr.update()

        hist_resume_btn.click(
            fn=lambda jd, s, si, c: _hist_resume(jd, False, s, si, c),
            inputs=[selected_job_dir_tb, settings_state, system_state, caps_state],
            outputs=[hist_status_tb, current_job_dir_state, hist_download_zip],
        )
        hist_retry_btn.click(
            fn=lambda jd, s, si, c: _hist_resume(jd, True, s, si, c),
            inputs=[selected_job_dir_tb, settings_state, system_state, caps_state],
            outputs=[hist_status_tb, current_job_dir_state, hist_download_zip],
        )

        def _hist_package(job_dir_str: str, cur_settings_dict: dict[str, Any]):
            if not job_dir_str:
                return "Select or paste a job directory first.", gr.update(visible=False), gr.update(visible=False)
            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                jdir = Path(job_dir_str).expanduser().resolve()
                pkg = mgr.package_job(jdir)
                m_path = jdir / "manifest.csv"
                return (
                    f"Packaged verified output ZIP: {pkg.zip_path} ({pkg.image_count} images).",
                    gr.update(value=str(pkg.zip_path), visible=True),
                    gr.update(value=str(m_path), visible=m_path.is_file()),
                )
            except LaunderLabError as exc:
                return exc.user_message, gr.update(visible=False), gr.update(visible=False)

        hist_package_btn.click(
            fn=_hist_package,
            inputs=[selected_job_dir_tb, settings_state],
            outputs=[hist_status_tb, hist_download_zip, hist_download_manifest],
        )

        def _hist_recover_lock(job_dir_str: str, cur_settings_dict: dict[str, Any]):
            if not job_dir_str:
                return "Select a job directory first.", gr.update()
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            mgr = JobManager(settings=cur_settings, registry=reg)
            try:
                recovered = mgr.recover_job_lock(Path(job_dir_str))
                msg = "Recovered stale lock." if recovered else "No lock file present."
                return msg, _job_history_rows(cur_settings)
            except LaunderLabError as exc:
                return exc.user_message, gr.update()

        hist_recover_lock_btn.click(
            fn=_hist_recover_lock,
            inputs=[selected_job_dir_tb, settings_state],
            outputs=[hist_status_tb, jobs_df],
        )

        def _hist_delete_job(job_dir_str: str, cur_settings_dict: dict[str, Any]):
            if not job_dir_str:
                return "Select a job directory first.", gr.update()
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            mgr = JobManager(settings=cur_settings, registry=reg)
            try:
                mgr.delete_job(Path(job_dir_str))
                return f"Deleted job directory {job_dir_str}.", _job_history_rows(cur_settings)
            except LaunderLabError as exc:
                return exc.user_message, gr.update()

        hist_delete_btn.click(
            fn=_hist_delete_job,
            inputs=[selected_job_dir_tb, settings_state],
            outputs=[hist_status_tb, jobs_df],
        )

        # ---- Settings & Reset Tab ----
        def _save_settings_ui(
            data_root_str: str,
            cache_dir_str: str,
            ws_dir: str,
            max_zip: float,
            max_ext: float,
            max_px: float,
            retention: float,
            port: float,
            allow_risky: bool,
        ):
            paths = resolve_storage_paths(
                data_root=data_root_str or None,
                model_cache_dir=cache_dir_str or None,
            )
            updated = AppSettings(
                data_root=str(paths.data_root),
                model_cache_dir=str(paths.model_cache_dir),
                workspace_dir=ws_dir or str(paths.jobs_dir),
                max_archive_size_mb=int(max_zip),
                max_extracted_size_mb=int(max_ext),
                max_image_pixels=int(max_px),
                temp_retention_hours=int(retention),
                default_host="127.0.0.1",
                default_port=int(port),
                allow_risky_overrides=bool(allow_risky),
            )
            saved_path = save_app_settings(updated)
            return updated.to_dict(), f"Saved settings to {saved_path}"

        save_settings_btn.click(
            fn=_save_settings_ui,
            inputs=[
                set_data_root_tb,
                set_cache_dir_tb,
                set_workspace_tb,
                set_max_zip_num,
                set_max_ext_num,
                set_max_px_num,
                set_retention_num,
                set_port_num,
                set_risky_cb,
            ],
            outputs=[settings_state, settings_status_tb],
        )

        def _clean_tmp_ui(cur_settings_dict: dict[str, Any]):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            paths = resolve_storage_paths(
                data_root=cur_settings.data_root,
                model_cache_dir=cur_settings.model_cache_dir,
            )
            count = cleanup_tmp_dir(paths, retention_hours=cur_settings.temp_retention_hours)
            return f"Cleaned {count} expired temporary item(s) under {paths.tmp_dir}."

        clean_tmp_btn.click(
            fn=_clean_tmp_ui,
            inputs=[settings_state],
            outputs=[settings_status_tb],
        )

        def _reset_app_ui(
            confirm_text: str,
            keep_models: bool,
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            paths = resolve_storage_paths(
                data_root=cur_settings.data_root,
                model_cache_dir=cur_settings.model_cache_dir,
            )
            try:
                res = reset_application_data(
                    paths,
                    confirmation_text=confirm_text,
                    delete_models=not keep_models,
                )
                msg = (
                    f"Application data reset complete ({res['deleted_count']} item(s) removed; "
                    f"deleted_models={res['deleted_models']})."
                )
            except LaunderLabError as exc:
                msg = exc.user_message
            refreshed = _refresh_all_views(
                str(paths.data_root), str(paths.model_cache_dir), mode, profile_id
            )
            return (*refreshed, "", msg, _job_history_rows(cur_settings))

        reset_app_btn.click(
            fn=_reset_app_ui,
            inputs=[reset_confirm_tb, reset_keep_models_cb, settings_state, mode_dd, profile_dd],
            outputs=[
                system_state,
                caps_state,
                model_records_state,
                startup_banner_md,
                setup_summary_md,
                setup_readiness_df,
                setup_custom_cbg,
                system_md,
                capability_df,
                profile_dd,
                capability_html,
                reset_confirm_tb,
                reset_status_tb,
                jobs_df,
            ],
        )

        # Keep main_tabs referenced cleanly
        _ = main_tabs

    assert isinstance(demo, gr.Blocks)
    return demo


def launch_app(
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    prevent_thread_lock: bool = False,
) -> tuple[Any, str, str]:
    """Launch the Gradio app locally (127.0.0.1 by default, share=False)."""
    settings = load_app_settings()
    paths = resolve_storage_paths(
        data_root=settings.data_root,
        model_cache_dir=settings.model_cache_dir,
    )
    ws_path = str(Path(settings.workspace_dir).expanduser().resolve())
    Path(ws_path).mkdir(parents=True, exist_ok=True)
    app = build_app(settings=settings)
    return app.launch(
        server_name=server_name,
        server_port=server_port,
        share=False,
        prevent_thread_lock=prevent_thread_lock,
        allowed_paths=[ws_path, str(paths.data_root), str(Path.cwd())],
        css=CUSTOM_CSS,
    )
