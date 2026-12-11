"""Streamlined local-only Gradio interface backed by LaunderLab core services."""

from __future__ import annotations

import html
import ipaddress
import math
import os
import secrets
import shutil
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
from launderlab.hardware.capability import CapabilityResult
from launderlab.hardware.detector import SystemCapabilities
from launderlab.jobs.checkpoint import load_progress
from launderlab.jobs.manager import JobManager
from launderlab.jobs.processor import JobControl
from launderlab.models.registry import ModelProfile, ModelRegistry, load_model_registry
from launderlab.setup.model_cache import build_model_readiness_table
from launderlab.setup.offline_bundle import (
    BundleImportProfileResult,
    export_model_bundle,
    import_model_bundle,
    plan_model_export,
    verify_cached_models,
    verify_model_bundle,
)
from launderlab.startup_service import (
    StartupOverview,
    install_recommended_models,
    list_jobs_rich,
    open_local_folder,
    run_startup_checks,
    validate_all_cached_models,
)
from launderlab.storage.cleanup import cleanup_tmp_dir, reset_application_data
from launderlab.storage.model_cache import delete_cached_model
from launderlab.storage.paths import resolve_storage_paths

UI_THEME = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="zinc",
    radius_size="md",
)

CUSTOM_CSS = """
:root, :root.dark, :root .dark, body, grad-app {
    --body-background-fill: #f4f5f7 !important;
    --body-text-color: #18181b !important;
    --body-text-color-subdued: #52525b !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f8fafc !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #d4d4d8 !important;
    --block-label-background-fill: #f4f4f5 !important;
    --block-label-text-color: #3f3f46 !important;
    --block-title-background-fill: transparent !important;
    --block-title-text-color: #18181b !important;
    --block-info-text-color: #52525b !important;
    --panel-background-fill: #ffffff !important;
    --panel-border-color: #d4d4d8 !important;
    --input-background-fill: #ffffff !important;
    --input-background-fill-hover: #ffffff !important;
    --input-background-fill-focus: #ffffff !important;
    --input-border-color: #cbd5e1 !important;
    --border-color-primary: #d4d4d8 !important;
    --border-color-accent: #93c5fd !important;
    --checkbox-background-color: #ffffff !important;
    --checkbox-label-background-fill: #ffffff !important;
    --checkbox-label-background-fill-hover: #f4f4f5 !important;
    --checkbox-label-text-color: #18181b !important;
    --button-secondary-background-fill: #ffffff !important;
    --button-secondary-background-fill-hover: #f4f4f5 !important;
    --button-secondary-border-color: #cbd5e1 !important;
    --button-secondary-text-color: #18181b !important;
    --accordion-text-color: #18181b !important;
    --table-text-color: #18181b !important;
    --table-even-background-fill: #ffffff !important;
    --table-odd-background-fill: #f8fafc !important;
    --table-row-focus: #eff6ff !important;
    --color-accent-soft: #eff6ff !important;
    --code-background-fill: #f1f5f9 !important;
    --block-border-width: 1px !important;
}
html, body, gradio-app {
    background: #f4f5f7 !important;
    color: #18181b !important;
    max-width: 100vw !important;
    overflow-x: clip !important;
}
.gradio-container {
    background: #f4f5f7 !important;
    color: #18181b !important;
    width: 100% !important;
    max-width: 1220px !important;
    margin: 0 auto !important;
    padding: 14px 20px 32px 20px !important;
    box-sizing: border-box !important;
    overflow-x: clip !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans", Ubuntu, Arial, sans-serif !important;
    font-variant-numeric: tabular-nums;
}
.gradio-container .contain,
.gradio-container .tabs,
.gradio-container .tab-wrapper,
.gradio-container .tabitem,
.gradio-container .row,
.gradio-container .column {
    max-width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
}
.gradio-container [role="tablist"],
.gradio-container .tab-nav {
    display: flex !important;
    flex-wrap: wrap !important;
    white-space: normal !important;
    max-width: 100% !important;
    width: 100% !important;
    overflow: visible !important;
    gap: 4px 8px !important;
}
.gradio-container code,
.gradio-container pre {
    background: #f1f5f9 !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 4px !important;
    padding: 1px 5px !important;
    font-size: 0.9em !important;
}
.gradio-container pre {
    padding: 10px 12px !important;
    overflow-x: auto !important;
}
.gradio-container pre code {
    border: none !important;
    padding: 0 !important;
}
.gradio-container .prose,
.gradio-container .md,
.gradio-container .md p {
    background: transparent !important;
}
.gradio-container .gr-accordion,
.gradio-container .accordion {
    border: 1px solid #d4d4d8 !important;
    border-radius: 8px !important;
    background: #f8fafc !important;
    padding: 0 !important;
    overflow: hidden !important;
    box-sizing: border-box !important;
}
.gradio-container .gr-accordion > button.label-wrap,
.gradio-container .accordion > button.label-wrap {
    padding: 10px 14px !important;
    margin: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
    background: transparent !important;
}
.gradio-container .gr-accordion > [data-testid="accordion-content"] {
    padding: 4px 14px 14px 14px !important;
    background: #ffffff !important;
    border-top: 1px solid #e4e4e7 !important;
    overflow-x: hidden !important;
    box-sizing: border-box !important;
}
.gradio-container .gr-accordion .table-wrap,
.gradio-container .accordion .table-wrap {
    overflow-x: auto !important;
    max-width: 100% !important;
}
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container p,
.gradio-container span,
.gradio-container label {
    color: inherit;
}
.gradio-container button:not(:disabled),
.gradio-container summary,
.gradio-container select:not(:disabled),
.gradio-container input[type="checkbox"]:not(:disabled),
.gradio-container input[type="radio"]:not(:disabled),
.gradio-container [role="tab"] {
    cursor: pointer !important;
}
.gradio-container button:disabled,
.gradio-container select:disabled,
.gradio-container input:disabled {
    cursor: not-allowed !important;
}
.gradio-container button:focus-visible,
.gradio-container input:focus-visible,
.gradio-container select:focus-visible,
.gradio-container textarea:focus-visible,
.gradio-container summary:focus-visible,
.gradio-container [role="tab"]:focus-visible {
    outline: 2px solid #1d4ed8 !important;
    outline-offset: 2px !important;
}
.gradio-container button[role="tab"] {
    color: #52525b !important;
    font-weight: 600 !important;
    min-height: 40px !important;
}
.gradio-container button[role="tab"][aria-selected="true"] {
    color: #1d4ed8 !important;
}
.gradio-container button.primary,
.gradio-container button.secondary,
.gradio-container button.stop {
    min-height: 40px !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
.gradio-container .ll-primary-cta {
    min-height: 44px !important;
    font-size: 15px !important;
}
.gradio-container table.file-preview,
.gradio-container .file-preview,
.gradio-container .file-preview-holder,
.gradio-container .file-preview tr,
.gradio-container .file-preview td {
    background: #ffffff !important;
    color: #18181b !important;
}
.gradio-container .file-preview td a {
    color: #1d4ed8 !important;
}
.ll-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px 16px;
    padding: 4px 2px 12px 2px;
    border-bottom: 1px solid #e4e4e7;
    margin-bottom: 10px;
}
.ll-header-meta {
    font-size: 13px;
    color: #52525b;
    font-weight: 500;
}
.ll-panel {
    background: #ffffff !important;
    border: 1px solid #d4d4d8 !important;
    border-radius: 12px !important;
    padding: 18px 20px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
    gap: 12px !important;
}
.ll-panel > .form {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
.ll-panel .gr-box,
.ll-panel .block {
    box-shadow: none !important;
}
.ll-panel > .html-container,
.ll-panel > .block.padded:not(.gr-accordion) {
    border: none !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    background: transparent !important;
}
.ll-panel-head {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding-bottom: 10px;
    border-bottom: 1px solid #f1f5f9;
    margin-bottom: 2px;
}
.ll-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    flex-shrink: 0;
    border-radius: 6px;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1d4ed8;
    font-size: 13px;
    font-weight: 700;
    margin-top: 1px;
}
.ll-panel-title {
    font-size: 15px;
    font-weight: 700;
    color: #18181b;
    line-height: 1.3;
}
.ll-panel-sub {
    font-size: 13px;
    color: #52525b;
    margin-top: 2px;
    line-height: 1.4;
}
.ll-compact-row {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 10px !important;
    align-items: center !important;
}
.ll-compact-row > * {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 118px !important;
}
.ll-transport-row {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 8px !important;
    align-items: center !important;
}
.ll-transport-row > * {
    flex: 1 1 0 !important;
    min-width: 0 !important;
}
.ll-preview-row {
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 8px !important;
}
.ll-preview-row > * {
    min-width: 0 !important;
    width: 100% !important;
}
.ll-compact-file .upload-container,
.ll-compact-file .file-preview-holder {
    min-height: 112px !important;
}
.ll-card {
    background: #ffffff;
    border: 1px solid #d4d4d8;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.ll-card-flat {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 12px 14px;
}
.ll-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin: 4px 0;
}
.ll-grid-3 .ll-card {
    margin-bottom: 0;
    min-height: 108px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.ll-stat-label {
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #52525b;
    font-weight: 600;
}
.ll-stat-value {
    font-size: 18px;
    font-weight: 700;
    color: #18181b;
    margin-top: 4px;
}
.ll-muted {
    font-size: 13px;
    color: #52525b;
    margin-top: 4px;
    line-height: 1.45;
}
.ll-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
}
.ll-pill-green { background: #dcfce7; color: #166534; }
.ll-pill-amber { background: #ffedd5; color: #9a3412; }
.ll-pill-red { background: #fee2e2; color: #991b1b; }
.ll-pill-blue { background: #eff6ff; color: #1d4ed8; }
.ll-pill-gray { background: #f4f4f5; color: #3f3f46; }
.ll-progress-wrap {
    width: 100%;
    background: #e4e4e7;
    border-radius: 999px;
    height: 10px;
    overflow: hidden;
    margin: 8px 0;
}
.ll-progress-fill {
    background: #2563eb;
    height: 100%;
    transition: width 0.25s ease;
}
.ll-job-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
    margin: 4px 0;
}
.ll-radio-cards .wrap {
    display: grid !important;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)) !important;
    gap: 10px !important;
}
.ll-radio-cards label {
    background: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
    padding: 12px 14px !important;
}
.ll-summary-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 12px 14px;
}
.ll-kv-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    padding: 6px 0;
    border-bottom: 1px solid #e2e8f0;
    font-size: 13px;
}
.ll-kv-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}
.ll-kv-key {
    color: #52525b;
    font-weight: 500;
}
.ll-kv-val {
    color: #18181b;
    font-weight: 600;
    text-align: right;
}
.ll-sticky-col {
    position: sticky;
    top: 14px;
    align-self: flex-start;
}
@media (max-width: 900px) {
    .ll-sticky-col {
        position: static;
    }
    .ll-grid-3 {
        grid-template-columns: 1fr;
    }
    .ll-create-row,
    .ll-stack-mobile {
        flex-direction: column !important;
    }
    .ll-compact-row > * {
        width: 100% !important;
    }
}
@media (max-width: 640px) {
    .gradio-container,
    .gradio-container > .main,
    .gradio-container > .main > .wrap {
        padding-left: 8px !important;
        padding-right: 8px !important;
    }
    .gradio-container {
        padding-top: 10px !important;
        padding-bottom: 24px !important;
    }
    .ll-panel {
        padding: 14px !important;
    }
    .gradio-container button[role="tab"] {
        padding: 6px 8px !important;
        font-size: 13px !important;
    }
    .ll-preview-row {
        grid-template-columns: 1fr !important;
    }
}
@media (prefers-reduced-motion: reduce) {
    .ll-progress-fill {
        transition: none !important;
    }
}
"""


class ActiveJobCoordinator:
    """Coordinates one local background processing worker for the Gradio UI."""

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
                raise LaunderLabError("A job is already running. Pause or cancel it before starting another.")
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
                    self.last_error = f"Processing error: {exc}"

            t = threading.Thread(target=_worker, daemon=True, name=f"launderlab-{job_dir.name}")
            self.thread = t
            t.start()

    def request_pause(self) -> str:
        with self._lock:
            if self.control and self.thread and self.thread.is_alive():
                self.control.request_pause()
                return "Pause requested. Finishing the current image cleanly..."
            return "No job is currently running."

    def request_cancel(self) -> str:
        with self._lock:
            if self.control and self.thread and self.thread.is_alive():
                self.control.request_cancel()
                return "Cancel requested. Completed outputs will be preserved."
            return "No job is currently running."


def _pill_class(status: str) -> str:
    if status in {"available", "completed", "Ready"}:
        return "ll-pill-green"
    if status in {"available_with_restrictions", "experimental", "paused", "completed_with_errors", "Hardware changed — recheck recommended"}:
        return "ll-pill-amber"
    if status in {"blocked", "failed", "cancelled", "Models missing"}:
        return "ll-pill-red"
    if status in {"running"}:
        return "ll-pill-blue"
    return "ll-pill-gray"


def _friendly_model_badge(cap: CapabilityResult, rec_cached: bool, rec_validated: bool) -> str:
    if cap.is_blocked:
        return "Blocked"
    if rec_validated:
        return "✓ Ready"
    if cap.status == "available_with_restrictions":
        return "Restricted"
    if cap.status == "experimental":
        return "Experimental"
    if rec_cached:
        return "Cached"
    return "Not installed"


def _friendly_model_choices(
    profiles: list[ModelProfile],
    overview: StartupOverview,
) -> list[tuple[str, str]]:
    records = overview.startup.model_records
    choices: list[tuple[str, str]] = []
    for prof in profiles:
        cap = overview.capabilities[prof.id]
        rec = records.get(prof.id)
        badge = _friendly_model_badge(
            cap,
            bool(rec and rec.cached),
            bool(rec and rec.runtime_validated),
        )
        short_name = prof.label.replace(" encode-decode", "").replace(" Empty-Prompt", "")
        choices.append((f"{short_name} ({badge})", prof.id))
    return choices


def _friendly_profile_short_name(profile_id: str) -> str:
    return {
        "sd15_vae": "SD 1.5 VAE",
        "sd15_pipeline_vae": "SD 1.5 Pipeline VAE",
        "sd21_vae": "SD 2.1 VAE",
        "sdxl_vae": "SDXL VAE",
        "sd15_img2img": "SD 1.5 Img2Img",
        "sd21_img2img": "SD 2.1 Img2Img",
        "sdxl_img2img": "SDXL Img2Img",
    }.get(profile_id, profile_id.replace("_", " ").title())


def _render_home_hero_html(overview: StartupOverview) -> str:
    sys_info = overview.system
    vram_str = (
        f"{sys_info.vram_free_gb:.1f} / {sys_info.vram_total_gb:.1f} GB"
        if sys_info.cuda_available and sys_info.vram_free_gb is not None and sys_info.vram_total_gb is not None
        else "CPU mode"
    )
    gpu_str = sys_info.gpu_name or "No CUDA GPU detected"
    pill_cls = _pill_class(overview.system_status_label)

    if overview.startup.needs_first_run_setup:
        rec_names = ", ".join(
            _friendly_profile_short_name(k) for k in overview.bundle.recommended_profiles
        ) or "SD 1.5 VAE"
        return (
            "<div>"
            "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'>"
            "<div><h2 style='margin:0;font-size:20px;'>Welcome to LaunderLab</h2>"
            "<div class='ll-muted'>Hardware and local model cache checked on startup.</div></div>"
            "<span class='ll-pill ll-pill-blue'>First launch setup</span>"
            "</div>"
            f"<div class='ll-kv-row' style='margin-top:12px;'><span class='ll-kv-key'>Detected hardware</span><span class='ll-kv-val'>{html.escape(gpu_str)} ({html.escape(vram_str)})</span></div>"
            f"<div class='ll-kv-row'><span class='ll-kv-key'>Recommended bundle</span><span class='ll-kv-val'>{html.escape(rec_names)} (~{overview.bundle.total_recommended_download_gb:.1f} GB for uncached models)</span></div>"
            "<div class='ll-muted' style='margin-top:10px;'>Install the recommended bundle below to validate models cleanly, or skip to enter limited mode.</div>"
            "</div>"
        )

    return (
        "<div>"
        "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'>"
        "<div><h2 style='margin:0;font-size:20px;'>Workspace ready</h2>"
        f"<div class='ll-muted'>System status: <span class='ll-pill {pill_cls}'>{html.escape(overview.system_status_label)}</span></div></div>"
        f"<div class='ll-muted'>v{__version__} · Local-only</div>"
        "</div>"
        "<div class='ll-grid-3' style='margin-top:14px;'>"
        f"<div class='ll-card-flat'><div class='ll-stat-label'>GPU</div><div class='ll-stat-value' style='font-size:15px;'>{html.escape(gpu_str)}</div>"
        f"<div class='ll-muted'>VRAM: {html.escape(vram_str)}</div></div>"
        f"<div class='ll-card-flat'><div class='ll-stat-label'>Models ready</div><div class='ll-stat-value'>{overview.ready_model_count} validated</div>"
        f"<div class='ll-muted'>{overview.cached_model_count} cached locally</div></div>"
        f"<div class='ll-card-flat'><div class='ll-stat-label'>Unfinished jobs</div><div class='ll-stat-value'>{overview.unfinished_job_count}</div>"
        f"<div class='ll-muted'>{'Ready to resume' if overview.unfinished_job_count else 'No interrupted jobs'}</div></div>"
        "</div></div>"
    )


def _render_home_cards_html(overview: StartupOverview) -> str:
    sys_info = overview.system
    hw_state = "CUDA available" if sys_info.cuda_available else "CPU fallback mode"
    hw_sub = sys_info.gpu_name or "CPU execution only"
    hw_pill = "ll-pill-green" if sys_info.cuda_available else "ll-pill-amber"

    m_ready = overview.ready_model_count
    m_cached = overview.cached_model_count
    m_pill = "ll-pill-green" if m_ready > 0 else ("ll-pill-amber" if m_cached > 0 else "ll-pill-gray")
    m_text = f"{m_ready} validated" if m_ready > 0 else f"{m_cached} cached"

    j_unfin = overview.unfinished_job_count
    j_pill = "ll-pill-amber" if j_unfin > 0 else "ll-pill-green"
    j_text = f"{j_unfin} unfinished" if j_unfin > 0 else "All clear"

    return (
        "<div class='ll-grid-3'>"
        "<div class='ll-card'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;'>"
        "<strong>Hardware</strong>"
        f"<span class='ll-pill {hw_pill}'>{html.escape(hw_state)}</span></div>"
        f"<div class='ll-muted' style='margin-top:10px;'>{html.escape(hw_sub)}</div>"
        "</div>"
        "<div class='ll-card'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;'>"
        "<strong>Models</strong>"
        f"<span class='ll-pill {m_pill}'>{html.escape(m_text)}</span></div>"
        f"<div class='ll-muted' style='margin-top:10px;'>{len(overview.bundle.recommended_profiles)} recommended for your hardware</div>"
        "</div>"
        "<div class='ll-card'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;'>"
        "<strong>Jobs</strong>"
        f"<span class='ll-pill {j_pill}'>{html.escape(j_text)}</span></div>"
        f"<div class='ll-muted' style='margin-top:10px;'>Stored persistently in your workspace</div>"
        "</div>"
        "</div>"
    )


def _render_technical_details_md(overview: StartupOverview) -> str:
    sys_info = overview.system
    lines = [
        f"- **OS:** `{sys_info.platform_str}`",
        f"- **Python / PyTorch:** `{sys_info.python_version}` / `{sys_info.pytorch_version}` (`CUDA={sys_info.cuda_available}`)",
        f"- **CUDA Check:** {overview.cuda_check.message}",
        f"- **Data directory:** `{overview.paths.data_root}`",
        f"- **Model cache:** `{overview.paths.model_cache_dir}`",
        f"- **Free disk / RAM:** `{sys_info.disk_free_gb:.1f} GB` disk | `{sys_info.ram_available_gb:.1f} / {sys_info.ram_total_gb:.1f} GB` RAM",
        "",
        "**Model Capabilities:**",
    ]
    for row in overview.bundle.readiness_rows:
        lines.append(
            f"- `{row.profile_id}` (`{row.model_id}`): {row.hardware_status} · {row.readiness_summary}"
        )
    return "\n".join(lines)


def _render_model_note_html(profile: ModelProfile, overview: StartupOverview) -> str:
    cap = overview.capabilities[profile.id]
    rec = overview.startup.model_records.get(profile.id)
    downloaded = bool(rec and rec.downloaded)
    loadable = bool(rec and rec.loadable)
    validated = bool(rec and rec.runtime_validated)

    badge = _friendly_model_badge(cap, bool(rec and rec.cached), validated)
    hw_label = {
        "available": "compatible",
        "available_with_restrictions": "compatible (restricted)",
        "experimental": "compatible (experimental)",
        "blocked": "blocked",
    }.get(cap.status, cap.status)

    if cap.is_blocked:
        status_text = "Blocked"
    elif validated:
        status_text = "Ready"
    elif loadable:
        status_text = "Loadable (dry-run pending)"
    elif downloaded:
        status_text = "Cached (validation pending)"
    else:
        status_text = "Available after download"

    pill = _pill_class(cap.status)
    short_name = profile.label.replace(" encode-decode", "").replace(" Empty-Prompt", "")
    extra = ""
    if cap.restrictions:
        extra = f"<div class='ll-muted'>Restrictions: {html.escape('; '.join(cap.restrictions))}</div>"
    parity_note = ""
    if profile.id == "sd15_vae":
        parity_note = (
            "<div class='ll-muted'><strong>Research parity note:</strong> Uses "
            "<code>stabilityai/sd-vae-ft-mse</code>, which differs from <code>sd15_img2img</code>'s built-in "
            "<code>vae/</code> weights. Choose <code>sd15_pipeline_vae</code> for matched <code>s = 0</code> vs <code>s &gt; 0</code> experiments.</div>"
        )
    elif profile.id == "sd15_pipeline_vae":
        parity_note = (
            "<div class='ll-muted'><strong>Matched decoder:</strong> Shares identical <code>vae_id</code> "
            "and <code>vae/</code> weights with <code>sd15_img2img</code> (recommended for <code>s = 0</code> baseline).</div>"
        )
    elif profile.id == "sdxl_vae":
        parity_note = (
            "<div class='ll-muted'><strong>Research parity note:</strong> Uses "
            "<code>stabilityai/sdxl-vae</code>; verify <code>vae_id</code> alignment if comparing with <code>sdxl_img2img</code>.</div>"
        )
    return (
        "<div class='ll-card-flat' style='margin-top:4px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;'>"
        f"<strong>{html.escape(short_name)}</strong>"
        f"<span class='ll-pill {pill}'>{html.escape(badge)}</span>"
        "</div>"
        "<div class='ll-muted' style='margin-top:6px;'>"
        f"Hardware: <strong>{html.escape(hw_label)}</strong> · "
        f"Downloaded: <strong>{'yes' if downloaded else 'no'}</strong> · "
        f"Loadable: <strong>{'yes' if loadable else 'no'}</strong> · "
        f"Validated: <strong>{'yes' if validated else 'no'}</strong>"
        "</div>"
        f"<div class='ll-muted'>Status: <strong>{html.escape(status_text)}</strong> · {html.escape(cap.reason)}</div>"
        f"{extra}"
        f"{parity_note}"
        "</div>"
    )


def _render_review_summary_html(
    *,
    input_count: int | None,
    mode: str,
    profile: ModelProfile,
    strength: float,
    output_format: str,
    est_seconds: float | None,
    req_bytes: int | None,
) -> str:
    count_str = f"{input_count:,} images" if input_count is not None else "No dataset uploaded yet"
    mode_str = "VAE encode–decode" if mode == "vae_encode_decode" else "Stable Diffusion img2img"
    short_name = profile.label.replace(" encode-decode", "").replace(" Empty-Prompt", "")
    eff_strength = 0.0 if mode == "vae_encode_decode" else strength

    if est_seconds is None:
        time_str = "--"
    elif est_seconds >= 90:
        time_str = f"~{est_seconds / 60.0:.1f} minutes"
    else:
        time_str = f"~{est_seconds:.1f} seconds"

    disk_str = f"~{req_bytes / (1024**3):.2f} GB" if req_bytes is not None else "--"

    return (
        "<div class='ll-summary-box'>"
        f"<div class='ll-kv-row'><span class='ll-kv-key'>Input dataset</span><span class='ll-kv-val'>{html.escape(count_str)}</span></div>"
        f"<div class='ll-kv-row'><span class='ll-kv-key'>Method</span><span class='ll-kv-val'>{html.escape(mode_str)}</span></div>"
        f"<div class='ll-kv-row'><span class='ll-kv-key'>Model</span><span class='ll-kv-val'>{html.escape(short_name)}</span></div>"
        f"<div class='ll-kv-row'><span class='ll-kv-key'>Strength</span><span class='ll-kv-val'>{eff_strength:.2f} ({html.escape(classify_strength_band(mode, eff_strength))})</span></div>"
        f"<div class='ll-kv-row'><span class='ll-kv-key'>Output format</span><span class='ll-kv-val'>{html.escape(output_format.upper())}</span></div>"
        f"<div class='ll-kv-row'><span class='ll-kv-key'>Estimated time</span><span class='ll-kv-val'>{html.escape(time_str)}</span></div>"
        f"<div class='ll-kv-row'><span class='ll-kv-key'>Required disk</span><span class='ll-kv-val'>{html.escape(disk_str)}</span></div>"
        "</div>"
    )


def _render_progress_html(
    completed: int,
    total: int,
    state: str,
    current_file: str | None,
    throughput: float,
    eta: float | None,
    *,
    failed: int = 0,
    skipped: int = 0,
) -> str:
    pct = int(round((completed / total) * 100)) if total > 0 else 0
    if eta is None:
        eta_str = "--"
    elif eta >= 90:
        eta_str = f"{eta / 60.0:.1f} min"
    else:
        eta_str = f"{eta:.1f}s"
    default_label = (
        "Done (output ZIP ready below)"
        if state in {"completed", "completed_with_errors"}
        else (
            "Stopped cleanly"
            if state in {"cancelled", "paused"}
            else "Waiting to start"
        )
    )
    cur = html.escape(current_file or default_label)
    pill = _pill_class(state)
    return (
        "<div class='ll-card-flat'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<strong>Progress: {completed} / {total} ({pct}%)</strong>"
        f"<span class='ll-pill {pill}'>{html.escape(state)}</span></div>"
        f"<div class='ll-progress-wrap'><div class='ll-progress-fill' style='width:{pct}%'></div></div>"
        f"<div class='ll-muted'>Completed: {completed} · Failed: {failed} · Skipped: {skipped}</div>"
        f"<div class='ll-muted'>Speed: {throughput:.2f} images/sec · Remaining: {eta_str}</div>"
        f"<div class='ll-muted'>Current image: <code>{cur}</code></div>"
        "</div>"
    )


def _render_job_cards_html(jobs: list[dict[str, Any]]) -> str:
    if not jobs:
        return (
            "<div class='ll-card-flat'>"
            "<strong>No jobs yet</strong>"
            "<div class='ll-muted'>Upload a ZIP in Create dataset to start your first laundering job.</div>"
            "</div>"
        )

    cards: list[str] = ["<div class='ll-job-grid'>"]
    for item in jobs:
        state = str(item["state"])
        pill = _pill_class(state)
        short_model = str(item["profile_label"]).replace(" encode-decode", "").replace(" Empty-Prompt", "")
        size_bytes = int(item["size_bytes"])
        size_mb = size_bytes / (1024**2)
        if size_bytes > 0 and size_bytes < 1024**2:
            size_str = f"{size_bytes / 1024:.1f} KB"
        elif size_mb >= 1024:
            size_str = f"{size_mb / 1024:.2f} GB"
        else:
            size_str = f"{size_mb:.1f} MB"
        date_str = str(item["created_at"])[:10]

        if state == "running":
            eta = item.get("eta_seconds")
            eta_s = f"{eta / 60:.1f} min" if eta and eta >= 90 else (f"{eta:.0f}s" if eta else "--")
            body = (
                f"<div>Progress: <strong>{item['completed']} / {item['total']}</strong></div>"
                f"<div class='ll-muted'>Speed: {item['throughput']:.2f} images/sec · Remaining: {eta_s}</div>"
            )
        elif state == "completed":
            body = (
                f"<div>Output: <strong>{item['completed']} images</strong></div>"
                f"<div class='ll-muted'>Created: {html.escape(date_str)} · Size: {size_str}</div>"
            )
        else:
            failed_note = f" ({item['failed']} failed)" if item["failed"] else ""
            body = (
                f"<div>Progress: <strong>{item['completed']} / {item['total']}</strong>"
                f"{failed_note}</div>"
                f"<div class='ll-muted'>Model: {html.escape(short_model)} · Strength: {float(item['strength']):.2f}</div>"
            )

        lock_badge = ""
        if item.get("lock_alive"):
            lock_badge = " <span class='ll-pill ll-pill-blue'>In use</span>"
        elif item.get("locked"):
            lock_badge = " <span class='ll-pill ll-pill-amber'>Stale lock</span>"

        cards.append(
            "<div class='ll-card' style='margin-bottom:0;'>"
            "<div style='display:flex;justify-content:space-between;align-items:center;gap:6px;'>"
            f"<strong>{html.escape(str(item['job_id']))}</strong>"
            f"<div><span class='ll-pill {pill}'>{html.escape(state)}</span>{lock_badge}</div>"
            "</div>"
            f"<div style='margin-top:8px;'>{body}</div>"
            "</div>"
        )
    cards.append("</div>")
    return "".join(cards)


def _read_log_tail(log_path: Path, max_lines: int = 80) -> str:
    if not log_path.is_file():
        return "No log entries recorded yet."
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]) or "No log entries recorded yet."


def _strength_presets_from_custom(val: float | None, mode: str) -> str:
    if mode == "vae_encode_decode":
        return "0.00 (locked for exact VAE encode–decode laundering)"
    if val is None:
        return "Enter a finite strength between 0.01 and 1.00"
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        return "Invalid strength: enter a finite number between 0.01 and 1.00"
    fval = float(val)
    if abs(fval) < 1e-9:
        return "Strength 0.00 uses VAE encode–decode mode. Switch methods above."
    if fval < 0.01 - 1e-9 or fval > 1.0 + 1e-9:
        return f"Invalid strength ({fval:.2f}): must be between 0.01 and 1.00"
    band = classify_strength_band(mode, fval)
    return f"Selected: {fval:.2f} ({band})"


def build_app(
    *,
    settings: AppSettings | None = None,
    registry: ModelRegistry | None = None,
) -> gr.Blocks:
    """Construct the streamlined 4-tab LaunderLab Gradio interface."""
    cfg_settings = settings or load_app_settings()
    reg = registry or load_model_registry()
    coordinator = ActiveJobCoordinator()

    initial_overview = run_startup_checks(settings=cfg_settings, registry=reg)
    vae_profiles = reg.list_profiles(mode="vae_encode_decode")
    default_profile = vae_profiles[0] if vae_profiles else reg.list_profiles()[0]
    initial_jobs = list_jobs_rich(cfg_settings, registry=reg)

    selectable_models = [
        (p.label.replace(" encode-decode", "").replace(" Empty-Prompt", ""), p.id)
        for p in reg.list_profiles()
        if not initial_overview.capabilities[p.id].is_blocked
    ]

    with gr.Blocks(
        title="LaunderLab",
        analytics_enabled=False,
    ) as demo:
        settings_state = gr.State(cfg_settings.to_dict())
        overview_state = gr.State(initial_overview)
        current_job_dir_state = gr.State("")
        validation_meta_state = gr.State({"count": None, "est_s": None, "req_bytes": None})

        gr.HTML(
            "<div class='ll-header'>"
            "<div><h1 style='margin:0;font-size:24px;letter-spacing:-0.01em;'>LaunderLab</h1>"
            "<div class='ll-muted' style='margin-top:2px;'>Local Stable Diffusion laundering dataset workbench</div></div>"
            f"<div class='ll-header-meta'>v{__version__} · 127.0.0.1 local workspace</div>"
            "</div>"
        )

        with gr.Tabs(selected="home", overflow_behavior="wrap") as main_tabs:
            # ================================================================
            # TAB 1: HOME
            # ================================================================
            with gr.Tab("Home", id="home"):
                with gr.Column(elem_classes=["ll-panel"]):
                    home_hero_html = gr.HTML(value=_render_home_hero_html(initial_overview))

                    with gr.Row(elem_classes=["ll-compact-row"]):
                        home_create_btn = gr.Button(
                            "Create dataset",
                            variant="primary",
                            visible=not initial_overview.startup.needs_first_run_setup,
                        )
                        home_resume_btn = gr.Button(
                            "Resume job",
                            variant="secondary",
                            visible=(
                                not initial_overview.startup.needs_first_run_setup
                                and initial_overview.unfinished_job_count > 0
                            ),
                        )
                        home_install_btn = gr.Button(
                            "Install recommended models",
                            variant="primary",
                            visible=initial_overview.startup.needs_first_run_setup,
                        )
                        home_skip_btn = gr.Button(
                            "Skip model download",
                            variant="secondary",
                            visible=initial_overview.startup.needs_first_run_setup,
                        )

                    with gr.Accordion(
                        "Customize first-run model selection",
                        open=False,
                        visible=initial_overview.startup.needs_first_run_setup,
                    ) as home_custom_acc:
                        home_custom_cbg = gr.CheckboxGroup(
                            label="Choose models to download and validate",
                            choices=selectable_models,
                            value=initial_overview.bundle.recommended_profiles,
                        )
                        home_license_cb = gr.Checkbox(
                            label="I accept upstream Stable Diffusion model licences for selected downloads.",
                            value=True,
                        )
                        home_install_custom_btn = gr.Button(
                            "Download and validate selected models", variant="secondary"
                        )

                    home_setup_status_tb = gr.Textbox(
                        label="Setup status",
                        visible=False,
                        interactive=False,
                        lines=5,
                    )

                home_cards_html = gr.HTML(value=_render_home_cards_html(initial_overview))

                with gr.Column(elem_classes=["ll-panel"]):
                    gr.HTML(
                        "<div class='ll-panel-head'>"
                        "<div><div class='ll-panel-title'>Workspace shortcuts and diagnostics</div>"
                        "<div class='ll-panel-sub'>Jump directly to model management or saved jobs, or inspect detected system telemetry.</div></div>"
                        "</div>"
                    )
                    with gr.Row(elem_classes=["ll-compact-row"]):
                        home_manage_models_btn = gr.Button("Manage models", variant="secondary")
                        home_open_jobs_btn = gr.Button("Open jobs", variant="secondary")

                    with gr.Accordion("View technical details", open=False):
                        home_tech_md = gr.Markdown(value=_render_technical_details_md(initial_overview))

            # ================================================================
            # TAB 2: CREATE DATASET
            # ================================================================
            with gr.Tab("Create dataset", id="create"), gr.Row(elem_classes=["ll-create-row"]):
                # Left column: Sequential configuration panels
                with gr.Column(scale=7):
                    with gr.Column(elem_classes=["ll-panel"]):
                        gr.HTML(
                            "<div class='ll-panel-head'>"
                            "<span class='ll-step-num'>1</span>"
                            "<div><div class='ll-panel-title'>Dataset archive</div>"
                            "<div class='ll-panel-sub'>Upload an image ZIP; unsupported files and Windows-unsafe filenames are isolated safely.</div></div>"
                            "</div>"
                        )
                        with gr.Row(equal_height=True, elem_classes=["ll-stack-mobile"]):
                            zip_upload = gr.File(
                                label="Upload ZIP archive",
                                file_types=[".zip"],
                                type="filepath",
                                elem_classes=["ll-compact-file"],
                            )
                            dataset_summary_tb = gr.Textbox(
                                label="Dataset check",
                                value="No dataset selected",
                                lines=5,
                                interactive=False,
                            )

                    with gr.Column(elem_classes=["ll-panel"]):
                        gr.HTML(
                            "<div class='ll-panel-head'>"
                            "<span class='ll-step-num'>2</span>"
                            "<div><div class='ll-panel-title'>Laundering method and model</div>"
                            "<div class='ll-panel-sub'>Choose exact s = 0 VAE encode-decode or low-strength empty-prompt img2img.</div></div>"
                            "</div>"
                        )
                        mode_radio = gr.Radio(
                            label="Laundering method",
                            show_label=False,
                            elem_classes=["ll-radio-cards"],
                            choices=[
                                (
                                    "VAE encode–decode: exact s = 0 laundering (fastest base case)",
                                    "vae_encode_decode",
                                ),
                                (
                                    "Stable Diffusion img2img: low-strength denoising (more VRAM)",
                                    "img2img",
                                ),
                            ],
                            value="vae_encode_decode",
                        )
                        profile_dd = gr.Dropdown(
                            label="Model profile",
                            choices=_friendly_model_choices(vae_profiles, initial_overview),
                            value=default_profile.id,
                        )
                        model_note_html = gr.HTML(
                            value=_render_model_note_html(default_profile, initial_overview)
                        )
                        with gr.Accordion("Model identifiers and licences", open=False):
                            model_ids_md = gr.Markdown(
                                value=(
                                    f"- **Model ID:** `{default_profile.model_id}`\n"
                                    f"- **VAE ID:** `{default_profile.vae_id}`\n"
                                    f"- **Licence:** {default_profile.license_note}"
                                )
                            )

                    with gr.Column(elem_classes=["ll-panel"]):
                        gr.HTML(
                            "<div class='ll-panel-head'>"
                            "<span class='ll-step-num'>3</span>"
                            "<div><div class='ll-panel-title'>Denoising strength and options</div>"
                            "<div class='ll-panel-sub'>Configure laundering intensity and optional pipeline overrides.</div></div>"
                            "</div>"
                        )
                        vae_strength_info = gr.Markdown(
                            value="**Strength: 0.00** (locked for exact VAE encode–decode laundering)",
                            visible=True,
                        )
                        with gr.Column(visible=False) as img2img_strength_group:
                            strength_preset_radio = gr.Radio(
                                label="Strength presets",
                                choices=["0.05", "0.10", "0.20", "Custom"],
                                value="0.10",
                            )
                            strength_num = gr.Number(
                                label="Custom strength (0.01-1.00)",
                                value=0.10,
                                step=0.01,
                                visible=False,
                            )
                            strength_selected_md = gr.Markdown(
                                value="Selected: **0.10** (`laundered_low`)"
                            )

                        with gr.Accordion("Advanced options (steps, scheduler, seed, format, post-processing)", open=False):
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                steps_num = gr.Number(
                                    label="Inference steps (img2img)",
                                    value=20,
                                    minimum=1,
                                    maximum=200,
                                    precision=0,
                                )
                                scheduler_dd = gr.Dropdown(
                                    label="Scheduler",
                                    choices=[
                                        "DDIMScheduler",
                                        "EulerDiscreteScheduler",
                                        "DPMSolverMultistepScheduler",
                                        "PNDMScheduler",
                                        "LMSDiscreteScheduler",
                                    ],
                                    value="DDIMScheduler",
                                )
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                latent_mode_dd = gr.Dropdown(
                                    label="VAE latent mode",
                                    choices=[("mean (deterministic)", "mean"), ("sample", "sample")],
                                    value="mean",
                                )
                                batch_override_num = gr.Number(
                                    label="Batch size", value=1, minimum=1, maximum=8, precision=0
                                )
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                seed_policy_dd = gr.Dropdown(
                                    label="Seed policy",
                                    choices=["derived", "fixed"],
                                    value="derived",
                                )
                                job_seed_num = gr.Number(label="Job seed", value=12345, precision=0)
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                output_fmt_dd = gr.Dropdown(
                                    label="Output format",
                                    choices=["png", "jpg", "webp"],
                                    value="png",
                                )
                                jpeg_quality_num = gr.Number(
                                    label="JPEG/WEBP quality", value=95, minimum=1, maximum=100, precision=0
                                )
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                image_policy_dd = gr.Dropdown(
                                    label="Padding / resize policy",
                                    choices=[
                                        ("Pad to multiple of 8 (recommended)", "pad_to_multiple_of_8"),
                                        ("Center crop", "center_crop"),
                                        ("Resize", "resize"),
                                    ],
                                    value="pad_to_multiple_of_8",
                                )
                                device_override_dd = gr.Dropdown(
                                    label="Device", choices=["auto", "cuda", "cpu"], value="auto"
                                )
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                dtype_override_dd = gr.Dropdown(
                                    label="Dtype",
                                    choices=["auto", "float16", "bfloat16", "float32"],
                                    value="auto",
                                )
                                offload_override_dd = gr.Dropdown(
                                    label="CPU offload",
                                    choices=["auto", "enabled", "disabled"],
                                    value="auto",
                                )
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                vae_slicing_cb = gr.Checkbox(label="VAE slicing", value=True)
                                attn_slicing_cb = gr.Checkbox(label="Attention slicing", value=True)
                                diag_export_cb = gr.Checkbox(
                                    label="Export diagnostic diff maps", value=False
                                )
                                risky_override_cb = gr.Checkbox(
                                    label="Allow risky hardware override", value=False
                                )
                            gr.Markdown("**Post-processing (optional robustness variant)**")
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                pp_enabled_cb = gr.Checkbox(
                                    label="Enable post-processing (preserves raw output)", value=False
                                )
                                pp_resize_num = gr.Number(label="Resize scale", value=None)
                                pp_interp_dd = gr.Dropdown(
                                    label="Interpolation",
                                    choices=["lanczos", "bilinear", "bicubic", "nearest"],
                                    value="lanczos",
                                )
                            with gr.Row(elem_classes=["ll-stack-mobile"]):
                                pp_jpeg_num = gr.Number(label="JPEG quality", value=None)
                                pp_blur_num = gr.Number(label="Blur radius", value=None)
                                pp_fmt_dd = gr.Dropdown(
                                    label="Format override",
                                    choices=["same", "png", "jpg", "webp"],
                                    value="same",
                                )

                # Right column: Sticky Run Summary + Execution & Outputs
                with gr.Column(scale=5, elem_classes=["ll-sticky-col"]):
                    with gr.Column(elem_classes=["ll-panel"]):
                        gr.HTML(
                            "<div class='ll-panel-head'>"
                            "<div><div class='ll-panel-title'>Run summary</div>"
                            "<div class='ll-panel-sub'>Confirm dataset settings before starting local inference.</div></div>"
                            "</div>"
                        )
                        review_summary_html = gr.HTML(
                            value=_render_review_summary_html(
                                input_count=None,
                                mode="vae_encode_decode",
                                profile=default_profile,
                                strength=0.0,
                                output_format="png",
                                est_seconds=None,
                                req_bytes=None,
                            )
                        )
                        confirm_cb = gr.Checkbox(
                            label="I have reviewed the dataset check and confirm starting local processing.",
                            value=False,
                        )
                        start_btn = gr.Button(
                            "Start processing",
                            variant="primary",
                            interactive=not initial_overview.capabilities[default_profile.id].is_blocked,
                            elem_classes=["ll-primary-cta"],
                        )
                        action_status_tb = gr.Textbox(
                            label="Status",
                            value="Upload a ZIP dataset on the left to begin.",
                            interactive=False,
                            lines=2,
                        )

                    with gr.Column(elem_classes=["ll-panel"]):
                        gr.HTML(
                            "<div class='ll-panel-head'>"
                            "<div><div class='ll-panel-title'>Progress and output</div>"
                            "<div class='ll-panel-sub'>Download buttons appear here automatically once laundered_dataset.zip is packaged.</div></div>"
                            "</div>"
                        )
                        progress_html = gr.HTML(
                            value=_render_progress_html(0, 0, "idle", None, 0.0, None)
                        )
                        with gr.Row(elem_classes=["ll-transport-row"]):
                            pause_btn = gr.Button("Pause", variant="secondary", size="sm")
                            resume_btn = gr.Button("Resume", variant="secondary", size="sm")
                            cancel_btn = gr.Button("Cancel", variant="stop", size="sm")

                        with gr.Row(elem_classes=["ll-compact-row"]):
                            download_zip_btn = gr.DownloadButton(
                                label="Download ZIP", variant="primary", visible=False
                            )
                            download_manifest_btn = gr.DownloadButton(
                                label="Download manifest", variant="secondary", visible=False
                            )

                        with gr.Row(elem_classes=["ll-preview-row"]):
                            preview_orig = gr.Image(label="Original", type="filepath", height=128)
                            preview_laun = gr.Image(label="Laundered", type="filepath", height=128)
                            preview_diff = gr.Image(label="Diff map", type="filepath", height=128)
                        preview_meta_tb = gr.Textbox(
                            label="Latest preview metrics",
                            interactive=False,
                            lines=2,
                        )

                        with gr.Accordion("View processing log", open=False):
                            log_box = gr.Textbox(label="Processing log", lines=10, interactive=False)

            # ================================================================
            # TAB 3: JOBS
            # ================================================================
            with gr.Tab("Jobs", id="jobs") as jobs_tab:
                with gr.Column(elem_classes=["ll-panel"]):
                    with gr.Row(elem_classes=["ll-compact-row"]):
                        gr.Markdown("### Saved and Active Jobs")
                        refresh_jobs_btn = gr.Button("Refresh list", variant="secondary", size="sm")

                    jobs_cards_html = gr.HTML(value=_render_job_cards_html(initial_jobs))

                with gr.Column(elem_classes=["ll-panel"]):
                    gr.HTML(
                        "<div class='ll-panel-head'>"
                        "<div><div class='ll-panel-title'>Selected job controls</div>"
                        "<div class='ll-panel-sub'>Download packaged ZIPs, inspect manifests, open local folders, or resume interrupted runs.</div></div>"
                        "</div>"
                    )
                    job_selector_dd = gr.Dropdown(
                        label="Select job",
                        choices=[
                            (
                                f"{j['job_id']} · {j['state']} ({j['completed']}/{j['total']})",
                                j["job_dir"],
                            )
                            for j in initial_jobs
                        ],
                        value=initial_jobs[0]["job_dir"] if initial_jobs else None,
                    )

                    with gr.Row(elem_classes=["ll-compact-row"]):
                        hist_resume_btn = gr.Button("Resume job", variant="primary")
                        hist_download_zip = gr.DownloadButton(
                            label="Download ZIP",
                            value=initial_jobs[0]["final_zip_path"] if initial_jobs and initial_jobs[0]["final_zip_path"] else None,
                            visible=bool(initial_jobs and initial_jobs[0]["final_zip_path"]),
                        )
                        hist_open_folder_btn = gr.Button("Open folder", variant="secondary")
                        hist_view_manifest = gr.DownloadButton(
                            label="View manifest",
                            value=initial_jobs[0]["manifest_path"] if initial_jobs and initial_jobs[0]["manifest_path"] else None,
                            visible=bool(initial_jobs and initial_jobs[0]["manifest_path"]),
                        )

                    with gr.Row(elem_classes=["ll-compact-row"]):
                        hist_retry_btn = gr.Button("Retry failed", variant="secondary", size="sm")
                        hist_package_btn = gr.Button("Package ZIP", variant="secondary", size="sm")
                        hist_recover_lock_btn = gr.Button(
                            "Recover stale lock (if crashed)", variant="secondary", size="sm"
                        )
                        hist_delete_btn = gr.Button("Delete job", variant="stop", size="sm")

                    hist_status_tb = gr.Textbox(label="Job action status", interactive=False, lines=2)

                    with gr.Accordion("View logs and technical details", open=False):
                        hist_log_tb = gr.Textbox(
                            label="Selected job log",
                            value=_read_log_tail(Path(initial_jobs[0]["log_path"]))
                            if initial_jobs and initial_jobs[0]["log_path"]
                            else "Select a job to inspect logs.",
                            lines=10,
                            interactive=False,
                        )

            # ================================================================
            # TAB 4: SETTINGS
            # ================================================================
            with gr.Tab("Settings", id="settings"):
                with gr.Column(elem_classes=["ll-panel"]):
                    gr.HTML(
                        "<div class='ll-panel-head'>"
                        "<div><div class='ll-panel-title'>Storage and safety limits</div>"
                        "<div class='ll-panel-sub'>Configure persistent workspace paths, model cache folder, and extraction bounds.</div></div>"
                        "</div>"
                    )
                    with gr.Row(elem_classes=["ll-stack-mobile"]):
                        set_data_root_tb = gr.Textbox(
                            label="Data directory", value=cfg_settings.data_root
                        )
                        set_cache_dir_tb = gr.Textbox(
                            label="Model cache directory", value=cfg_settings.model_cache_dir
                        )
                        set_retention_num = gr.Number(
                            label="Temporary-file retention (hours)",
                            value=cfg_settings.temp_retention_hours,
                            precision=0,
                        )
                    with gr.Row(elem_classes=["ll-stack-mobile"]):
                        set_max_zip_num = gr.Number(
                            label="Max input ZIP (MB)",
                            value=cfg_settings.max_archive_size_mb,
                            precision=0,
                        )
                        set_max_ext_num = gr.Number(
                            label="Max extracted size (MB)",
                            value=cfg_settings.max_extracted_size_mb,
                            precision=0,
                        )
                        set_max_px_num = gr.Number(
                            label="Max image pixels",
                            value=cfg_settings.max_image_pixels,
                            precision=0,
                        )
                    with gr.Row(elem_classes=["ll-compact-row"]):
                        save_settings_btn = gr.Button("Save changes", variant="primary")
                        open_data_folder_btn = gr.Button("Open data folder", variant="secondary")
                    settings_status_tb = gr.Textbox(label="Storage status", interactive=False)

                with gr.Column(elem_classes=["ll-panel"]):
                    gr.HTML(
                        "<div class='ll-panel-head'>"
                        "<div><div class='ll-panel-title'>Models and offline transfer</div>"
                        "<div class='ll-panel-sub'>Validate downloaded models, manage cached weights, or export/import USB archives.</div></div>"
                        "</div>"
                    )
                    model_cache_summary_md = gr.Markdown(value="")
                    with gr.Row(elem_classes=["ll-compact-row"]):
                        settings_validate_models_btn = gr.Button("Validate models", variant="secondary")
                        settings_download_rec_btn = gr.Button(
                            "Download recommended models", variant="secondary"
                        )
                        verify_cached_offline_btn = gr.Button(
                            "Verify cached models (offline)", variant="secondary"
                        )
                    with gr.Accordion("Manage downloaded models", open=False):
                        models_readiness_df = gr.Dataframe(
                            headers=[
                                "Profile",
                                "Status",
                                "Hardware",
                                "Downloaded",
                                "Cached",
                                "Loadable",
                                "Validated",
                                "Revision",
                                "Disk (GB)",
                                "Recommendation",
                            ],
                            value=[
                                [
                                    r.profile_id,
                                    r.readiness_summary,
                                    r.hardware_status,
                                    "Yes" if r.downloaded else "No",
                                    "Yes" if r.cached else "No",
                                    "Yes" if r.loadable else "No",
                                    "Yes" if r.runtime_validated else "No",
                                    (
                                        (
                                            lambda rec: str(rec.revision)[:12]
                                            if rec is not None and rec.revision
                                            else "-"
                                        )(initial_overview.startup.model_records.get(r.profile_id))
                                    ),
                                    r.disk_usage_gb,
                                    r.recommendation,
                                ]
                                for r in initial_overview.bundle.readiness_rows
                            ],
                            interactive=False,
                        )
                        with gr.Row():
                            dl_extra_cbg = gr.CheckboxGroup(
                                label="Download additional models",
                                choices=selectable_models,
                                value=[],
                            )
                            dl_extra_license_cb = gr.Checkbox(
                                label="Accept upstream model licences",
                                value=True,
                            )
                        with gr.Row(elem_classes=["ll-compact-row"]):
                            dl_extra_btn = gr.Button("Download selected models", variant="secondary")
                        with gr.Row():
                            rm_model_dd = gr.Dropdown(
                                label="Remove cached model",
                                choices=[p.id for p in reg.list_profiles()],
                                value=default_profile.id,
                            )
                            rm_model_btn = gr.Button("Remove cached files", variant="stop")
                    with gr.Accordion("Offline model transfer (USB / air-gapped bundle)", open=False):
                        gr.Markdown(
                            "Export validated models to a portable archive (`.tar.zst` or `.tar.gz`), "
                            "transfer via USB or external storage, and import offline on another machine with zero network access.\n\n"
                            "> **Environment warning:** Copying model files transfers weights and configs only, and does **not** install Python, PyTorch, or CUDA dependencies on the target computer. Always set up the target machine's local `.venv` cleanly (`./start.sh` or `.\\start.bat`)."
                        )
                        transfer_allow_pickle_cb = gr.Checkbox(
                            label="Allow unsafe legacy .bin pickle weights (security risk: opt in only for trusted bundles)",
                            value=False,
                            info="Only .safetensors weights are permitted by default because PyTorch .bin files can execute arbitrary code when loaded.",
                        )
                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("#### Export models")
                                export_profiles_cbg = gr.CheckboxGroup(
                                    label="Models to export (must be downloaded and validated)",
                                    choices=[
                                        (
                                            f"{p.label} (Validated)"
                                            if initial_overview.startup.model_records.get(p.id)
                                            and initial_overview.startup.model_records[p.id].runtime_validated
                                            else f"{p.label} (not validated yet)",
                                            p.id,
                                        )
                                        for p in reg.list_profiles()
                                    ],
                                    value=[
                                        p.id
                                        for p in reg.list_profiles()
                                        if initial_overview.startup.model_records.get(p.id)
                                        and initial_overview.startup.model_records[p.id].runtime_validated
                                    ],
                                )
                                export_dest_tb = gr.Textbox(
                                    label="Export archive path",
                                    value=str(
                                        initial_overview.paths.outputs_dir / "launderlab_models_bundle.tar.gz"
                                    ),
                                    info="Default .tar.gz works on both Windows and Linux with zero extra tools (or change extension to .tar.zst on Linux with zstd).",
                                )
                                with gr.Row(elem_classes=["ll-compact-row"]):
                                    export_estimate_btn = gr.Button(
                                        "Check bundle size and disk space", variant="secondary"
                                    )
                                    export_bundle_btn = gr.Button(
                                        "Export selected models", variant="primary"
                                    )
                                export_plan_md = gr.Markdown("")
                                export_download_file = gr.File(
                                    label="Exported model archive",
                                    interactive=False,
                                    visible=False,
                                )
                            with gr.Column():
                                gr.Markdown("#### Import offline model bundle")
                                import_bundle_file = gr.File(
                                    label="Upload bundle archive (.tar.zst or .tar.gz)",
                                    file_count="single",
                                    type="filepath",
                                    elem_classes=["ll-compact-file"],
                                )
                                import_bundle_path_tb = gr.Textbox(
                                    label="Or enter local archive path (e.g. USB drive)",
                                    placeholder="/media/usb/launderlab_models_sd15.tar.gz",
                                )
                                import_conflict_dd = gr.Dropdown(
                                    label="If a profile already exists in cache",
                                    choices=[
                                        ("Keep and verify matching revision (reject mismatch)", "ask"),
                                        ("Keep existing cached model", "keep"),
                                        ("Install differing revision alongside", "alongside"),
                                        ("Replace existing cached revision", "replace"),
                                    ],
                                    value="ask",
                                )
                                import_dry_run_cb = gr.Checkbox(
                                    label="Run hardware dry-run validation after offline load (recommended)",
                                    value=True,
                                )
                                with gr.Row(elem_classes=["ll-compact-row"]):
                                    verify_bundle_btn = gr.Button(
                                        "Verify bundle archive", variant="secondary"
                                    )
                                    import_bundle_btn = gr.Button(
                                        "Import offline model bundle", variant="primary"
                                    )
                        transfer_result_md = gr.Markdown("")
                        transfer_results_df = gr.Dataframe(
                            headers=[
                                "Profile",
                                "Model ID",
                                "Revision",
                                "Files Verified",
                                "Load Result",
                                "Hardware",
                                "Dry Run",
                                "Final Status",
                                "Details",
                            ],
                            value=[],
                            interactive=False,
                        )
                    models_action_tb = gr.Textbox(label="Model status", interactive=False, lines=2)

                with gr.Column(elem_classes=["ll-panel"]):
                    gr.HTML(
                        "<div class='ll-panel-head'>"
                        "<div><div class='ll-panel-title'>Hardware diagnostics</div>"
                        "<div class='ll-panel-sub'>Refresh live GPU, CUDA, RAM, and disk capability checks.</div></div>"
                        "</div>"
                    )
                    with gr.Row(elem_classes=["ll-compact-row"]):
                        run_hw_check_btn = gr.Button("Run hardware check", variant="secondary")
                    hw_status_tb = gr.Textbox(
                        label="Hardware check result",
                        value=f"{initial_overview.system.gpu_name or 'CPU-only'} · {initial_overview.cuda_check.message}",
                        interactive=False,
                    )
                    with gr.Accordion("View technical details", open=False):
                        settings_tech_md = gr.Markdown(
                            value=_render_technical_details_md(initial_overview)
                        )

                with gr.Column(elem_classes=["ll-panel"]):
                    gr.HTML(
                        "<div class='ll-panel-head'>"
                        "<div><div class='ll-panel-title'>Maintenance and danger zone</div>"
                        "<div class='ll-panel-sub'>Clean temporary scratch folders or reset local LaunderLab application data.</div></div>"
                        "</div>"
                    )
                    with gr.Row(elem_classes=["ll-compact-row"]):
                        clear_tmp_btn = gr.Button("Clear temporary files", variant="secondary")
                    with gr.Accordion("Reset application data", open=False):
                        gr.Markdown(
                            "Deleting resets setup settings, saved jobs, generated outputs, logs, and optionally downloaded models. "
                            "Type **DELETE** to confirm."
                        )
                        reset_keep_models_cb = gr.Checkbox(
                            label="Keep downloaded Hugging Face models", value=False
                        )
                        reset_confirm_tb = gr.Textbox(
                            label="Confirmation (type DELETE)", placeholder="DELETE"
                        )
                        reset_app_btn = gr.Button("Reset application data", variant="stop")
                    danger_status_tb = gr.Textbox(label="Cleanup / reset status", interactive=False)

        _ = main_tabs

        # ================================================================
        # SHARED REFRESH & EVENT WIRING
        # ================================================================

        def _short_rev(records: dict[str, Any], pid: str) -> str:
            rec = records.get(pid)
            rev = getattr(rec, "revision", None) if rec is not None else None
            return str(rev)[:12] if rev else "-"

        def _render_model_cache_summary(ov: StartupOverview) -> str:
            cached = [
                pid for pid, rec in ov.startup.model_records.items() if rec.cached
            ]
            validated = [
                pid for pid, rec in ov.startup.model_records.items() if rec.runtime_validated
            ]
            try:
                free_gb = round(shutil.disk_usage(ov.paths.model_cache_dir).free / (1024**3), 2)
            except OSError:
                free_gb = ov.system.disk_free_gb
            cached_txt = ", ".join(f"`{p}`" for p in cached) if cached else "None"
            val_txt = ", ".join(f"`{p}`" for p in validated) if validated else "None"
            return (
                f"**Model cache directory:** `{ov.paths.model_cache_dir}`  \n"
                f"**Free disk space:** {free_gb:.2f} GB &nbsp;|&nbsp; "
                f"**Cached profiles:** {cached_txt} &nbsp;|&nbsp; "
                f"**Validated:** {val_txt}"
            )

        model_cache_summary_md.value = _render_model_cache_summary(initial_overview)

        def _refresh_overview_bundle(
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            ov = run_startup_checks(settings=cur_settings, registry=reg)
            mode_profiles = reg.list_profiles(mode=mode)
            target_pid = (
                profile_id
                if profile_id in {p.id for p in mode_profiles}
                else mode_profiles[0].id
            )
            target_prof = reg.get(target_pid)
            model_rows = [
                [
                    r.profile_id,
                    r.readiness_summary,
                    r.hardware_status,
                    "Yes" if r.downloaded else "No",
                    "Yes" if r.cached else "No",
                    "Yes" if r.loadable else "No",
                    "Yes" if r.runtime_validated else "No",
                    _short_rev(ov.startup.model_records, r.profile_id),
                    r.disk_usage_gb,
                    r.recommendation,
                ]
                for r in ov.bundle.readiness_rows
            ]
            export_choices = [
                (
                    f"{p.label} (Validated)"
                    if ov.startup.model_records.get(p.id)
                    and ov.startup.model_records[p.id].runtime_validated
                    else f"{p.label} (not validated yet)",
                    p.id,
                )
                for p in reg.list_profiles()
            ]
            export_defaults = [
                p.id
                for p in reg.list_profiles()
                if ov.startup.model_records.get(p.id)
                and ov.startup.model_records[p.id].runtime_validated
            ]
            return (
                ov,
                _render_home_hero_html(ov),
                _render_home_cards_html(ov),
                _render_technical_details_md(ov),
                gr.update(visible=not ov.startup.needs_first_run_setup),
                gr.update(
                    visible=(
                        not ov.startup.needs_first_run_setup
                        and ov.unfinished_job_count > 0
                    )
                ),
                gr.update(visible=ov.startup.needs_first_run_setup),
                gr.update(visible=ov.startup.needs_first_run_setup),
                gr.update(visible=ov.startup.needs_first_run_setup),
                gr.update(
                    choices=_friendly_model_choices(mode_profiles, ov),
                    value=target_pid,
                ),
                _render_model_note_html(target_prof, ov),
                _render_model_cache_summary(ov),
                model_rows,
                gr.update(choices=export_choices, value=export_defaults),
                _render_technical_details_md(ov),
                f"{ov.system.gpu_name or 'CPU-only'} · {ov.cuda_check.message}",
            )

        _overview_outputs = [
            overview_state,
            home_hero_html,
            home_cards_html,
            home_tech_md,
            home_create_btn,
            home_resume_btn,
            home_install_btn,
            home_skip_btn,
            home_custom_acc,
            profile_dd,
            model_note_html,
            model_cache_summary_md,
            models_readiness_df,
            export_profiles_cbg,
            settings_tech_md,
            hw_status_tb,
        ]

        # ---- Home actions ----
        home_create_btn.click(
            fn=lambda: gr.Tabs(selected="create"), outputs=[main_tabs]
        )
        home_open_jobs_btn.click(
            fn=lambda: gr.Tabs(selected="jobs"), outputs=[main_tabs]
        )
        home_resume_btn.click(
            fn=lambda: gr.Tabs(selected="jobs"), outputs=[main_tabs]
        )
        home_manage_models_btn.click(
            fn=lambda: gr.Tabs(selected="settings"), outputs=[main_tabs]
        )

        def _home_setup_action(
            bundle_choice: str,
            custom_ids: list[str],
            accepted: bool,
            do_download: bool,
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            import time

            cur_settings = AppSettings.from_dict(cur_settings_dict)
            if do_download and bundle_choice == "custom" and not custom_ids:
                yield (
                    cur_settings_dict,
                    *(gr.update(),) * len(_overview_outputs),
                    gr.update(
                        value="Select at least one model before starting the download.",
                        visible=True,
                    ),
                )
                return
            if do_download and bundle_choice == "custom" and not accepted:
                yield (
                    cur_settings_dict,
                    *(gr.update(),) * len(_overview_outputs),
                    gr.update(
                        value="Please check the upstream model licence acceptance box before downloading.",
                        visible=True,
                    ),
                )
                return

            logs: list[str] = ["Checking your hardware and model cache..."]
            yield (
                cur_settings_dict,
                *(gr.update(),) * len(_overview_outputs),
                gr.update(value="\n".join(logs), visible=True),
            )

            result_box: dict[str, Any] = {}

            def _worker() -> None:
                try:
                    res = install_recommended_models(
                        bundle_choice=bundle_choice,
                        custom_profiles=custom_ids,
                        accept_licenses=accepted,
                        run_downloads=do_download,
                        run_validation=do_download,
                        data_root=cur_settings.data_root,
                        model_cache_dir=cur_settings.model_cache_dir,
                        registry=reg,
                        progress_callback=lambda pid, msg: logs.append(f"[{pid}] {msg}"),
                    )
                    if res.errors:
                        for err in res.errors:
                            logs.append(f"{err['profile']}: {err['error']}")
                    elif bundle_choice == "skip":
                        logs.append("Skipped model download. You can download models anytime under Settings.")
                    else:
                        logs.append(
                            f"Setup complete ({len(res.setup_state.validated_profiles)} model(s) validated)."
                        )
                    result_box["settings"] = load_app_settings().to_dict()
                except LaunderLabError as exc:
                    logs.append(exc.user_message)
                    result_box["settings"] = cur_settings_dict
                except Exception as exc:
                    logs.append(f"Setup failed: {exc}")
                    result_box["settings"] = cur_settings_dict

            worker = threading.Thread(target=_worker, daemon=True)
            worker.start()
            last_len = len(logs)
            while worker.is_alive():
                time.sleep(0.25)
                if len(logs) != last_len:
                    last_len = len(logs)
                    yield (
                        cur_settings_dict,
                        *(gr.update(),) * len(_overview_outputs),
                        gr.update(value="\n".join(logs[-12:]), visible=True),
                    )
            worker.join()

            updated_settings = result_box.get("settings", cur_settings_dict)
            refreshed = _refresh_overview_bundle(updated_settings, mode, profile_id)
            yield (
                updated_settings,
                *refreshed,
                gr.update(value="\n".join(logs[-12:]), visible=True),
            )

        def _click_install_recommended(
            cur_settings_dict: dict[str, Any], mode: str, profile_id: str
        ):
            yield from _home_setup_action(
                "recommended", [], True, True, cur_settings_dict, mode, profile_id
            )

        def _click_skip_setup(
            cur_settings_dict: dict[str, Any], mode: str, profile_id: str
        ):
            yield from _home_setup_action(
                "skip", [], False, False, cur_settings_dict, mode, profile_id
            )

        def _click_install_custom(
            custom_ids: list[str],
            accepted: bool,
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            yield from _home_setup_action(
                "custom", custom_ids, accepted, True, cur_settings_dict, mode, profile_id
            )

        home_install_btn.click(
            fn=_click_install_recommended,
            inputs=[settings_state, mode_radio, profile_dd],
            outputs=[settings_state, *_overview_outputs, home_setup_status_tb],
        )
        home_skip_btn.click(
            fn=_click_skip_setup,
            inputs=[settings_state, mode_radio, profile_dd],
            outputs=[settings_state, *_overview_outputs, home_setup_status_tb],
        )
        home_install_custom_btn.click(
            fn=_click_install_custom,
            inputs=[home_custom_cbg, home_license_cb, settings_state, mode_radio, profile_dd],
            outputs=[settings_state, *_overview_outputs, home_setup_status_tb],
        )

        # ---- Create dataset handlers ----
        def _current_strength(mode: str, preset: str, custom_val: float | None) -> float:
            if mode == "vae_encode_decode":
                return 0.0
            if preset == "Custom":
                if custom_val is None or isinstance(custom_val, bool):
                    return float("nan")
                return float(custom_val)
            return float(preset)

        def _on_zip_uploaded(
            zip_path: str | None,
            mode: str,
            profile_id: str,
            preset: str,
            custom_s: float | None,
            steps: float | None,
            out_fmt: str,
            image_policy: str,
            cur_settings_dict: dict[str, Any],
            ov: StartupOverview,
        ):
            prof = reg.get(profile_id)
            strength = _current_strength(mode, preset, custom_s)
            if not zip_path:
                summary = _render_review_summary_html(
                    input_count=None,
                    mode=mode,
                    profile=prof,
                    strength=strength,
                    output_format=out_fmt,
                    est_seconds=None,
                    req_bytes=None,
                )
                return "No dataset selected", "", {"count": None, "est_s": None, "req_bytes": None}, summary

            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                from launderlab.jobs.manager import generate_job_id

                job_dir = mgr.workspace_root / generate_job_id()
                preview_strength = (
                    strength
                    if mode == "vae_encode_decode"
                    else (max(0.01, min(1.0, strength)) if math.isfinite(strength) else 0.10)
                )
                tmp_cfg = JobConfig(
                    input_zip=str(zip_path),
                    output_dir=str(job_dir),
                    profile=profile_id,
                    mode=mode,
                    strength=preview_strength,
                    inference_steps=int(steps if steps is not None else 20),
                    output_format=out_fmt,
                    image_policy=image_policy,
                )
                tmp_cfg.validate(registry=reg)
                mgr.create_job(tmp_cfg, job_dir=job_dir, copy_input_zip=True)
                report, _ = mgr.validate_job(job_dir, system=ov.system)

                size_mb = report.extracted_size_bytes / (1024**2)
                size_str = f"{size_mb / 1024:.2f} GB" if size_mb >= 1024 else f"{size_mb:.1f} MB"
                ds_text = (
                    f"{report.supported_count:,} images detected\n"
                    f"{report.skipped_count} unsupported files skipped\n"
                    f"{report.corrupted_count} corrupted images found\n"
                    f"Estimated source size: {size_str}"
                )
                meta = {
                    "count": report.supported_count,
                    "est_s": report.estimated_duration_seconds,
                    "req_bytes": report.required_temp_bytes,
                }
                summary = _render_review_summary_html(
                    input_count=report.supported_count,
                    mode=mode,
                    profile=prof,
                    strength=strength,
                    output_format=out_fmt,
                    est_seconds=report.estimated_duration_seconds,
                    req_bytes=report.required_temp_bytes,
                )
                return ds_text, str(job_dir), meta, summary
            except LaunderLabError as exc:
                summary = _render_review_summary_html(
                    input_count=None,
                    mode=mode,
                    profile=prof,
                    strength=strength,
                    output_format=out_fmt,
                    est_seconds=None,
                    req_bytes=None,
                )
                return f"Dataset error: {exc.user_message}", "", {"count": None, "est_s": None, "req_bytes": None}, summary

        zip_upload.change(
            fn=_on_zip_uploaded,
            inputs=[
                zip_upload,
                mode_radio,
                profile_dd,
                strength_preset_radio,
                strength_num,
                steps_num,
                output_fmt_dd,
                image_policy_dd,
                settings_state,
                overview_state,
            ],
            outputs=[dataset_summary_tb, current_job_dir_state, validation_meta_state, review_summary_html],
        )

        def _on_mode_changed(
            mode: str,
            ov: StartupOverview,
            out_fmt: str,
            meta: dict[str, Any],
        ):
            mode_profiles = reg.list_profiles(mode=mode)
            first = mode_profiles[0]
            cap = ov.capabilities[first.id]
            s_val = 0.0 if mode == "vae_encode_decode" else 0.10
            id_md = (
                f"- **Model ID:** `{first.model_id}`\n"
                f"- **VAE ID:** `{first.vae_id}`\n"
                f"- **Licence:** {first.license_note}"
            )
            review = _render_review_summary_html(
                input_count=meta.get("count"),
                mode=mode,
                profile=first,
                strength=s_val,
                output_format=out_fmt,
                est_seconds=meta.get("est_s"),
                req_bytes=meta.get("req_bytes"),
            )
            return (
                gr.update(choices=_friendly_model_choices(mode_profiles, ov), value=first.id),
                _render_model_note_html(first, ov),
                id_md,
                gr.update(visible=(mode == "vae_encode_decode")),
                gr.update(visible=(mode == "img2img")),
                gr.update(value="0.10"),
                gr.update(value=0.10, visible=False),
                _strength_presets_from_custom(0.10, mode),
                gr.update(value=first.default_scheduler or "DDIMScheduler"),
                gr.update(interactive=not cap.is_blocked),
                review,
            )

        mode_radio.input(
            fn=_on_mode_changed,
            inputs=[mode_radio, overview_state, output_fmt_dd, validation_meta_state],
            outputs=[
                profile_dd,
                model_note_html,
                model_ids_md,
                vae_strength_info,
                img2img_strength_group,
                strength_preset_radio,
                strength_num,
                strength_selected_md,
                scheduler_dd,
                start_btn,
                review_summary_html,
            ],
        )

        def _on_profile_changed(
            profile_id: str,
            mode: str,
            preset: str,
            custom_s: float | None,
            out_fmt: str,
            ov: StartupOverview,
            meta: dict[str, Any],
        ):
            prof = reg.get(profile_id)
            cap = ov.capabilities[profile_id]
            s_val = _current_strength(mode, preset, custom_s)
            id_md = (
                f"- **Model ID:** `{prof.model_id}`\n"
                f"- **VAE ID:** `{prof.vae_id}`\n"
                f"- **Licence:** {prof.license_note}"
            )
            review = _render_review_summary_html(
                input_count=meta.get("count"),
                mode=mode,
                profile=prof,
                strength=s_val,
                output_format=out_fmt,
                est_seconds=meta.get("est_s"),
                req_bytes=meta.get("req_bytes"),
            )
            return (
                _render_model_note_html(prof, ov),
                id_md,
                gr.update(value=prof.default_scheduler or "DDIMScheduler"),
                gr.update(interactive=not cap.is_blocked),
                review,
            )

        profile_dd.input(
            fn=_on_profile_changed,
            inputs=[
                profile_dd,
                mode_radio,
                strength_preset_radio,
                strength_num,
                output_fmt_dd,
                overview_state,
                validation_meta_state,
            ],
            outputs=[model_note_html, model_ids_md, scheduler_dd, start_btn, review_summary_html],
        )

        def _on_strength_preset(
            preset: str,
            custom_s: float | None,
            mode: str,
            profile_id: str,
            out_fmt: str,
            meta: dict[str, Any],
        ):
            show_custom = preset == "Custom"
            s_val = _current_strength(mode, preset, custom_s)
            prof = reg.get(profile_id)
            review = _render_review_summary_html(
                input_count=meta.get("count"),
                mode=mode,
                profile=prof,
                strength=s_val,
                output_format=out_fmt,
                est_seconds=meta.get("est_s"),
                req_bytes=meta.get("req_bytes"),
            )
            return (
                gr.update(visible=show_custom),
                _strength_presets_from_custom(s_val, mode),
                review,
            )

        strength_preset_radio.input(
            fn=_on_strength_preset,
            inputs=[
                strength_preset_radio,
                strength_num,
                mode_radio,
                profile_dd,
                output_fmt_dd,
                validation_meta_state,
            ],
            outputs=[strength_num, strength_selected_md, review_summary_html],
        )

        def _on_custom_strength(
            custom_s: float | None,
            mode: str,
            profile_id: str,
            out_fmt: str,
            meta: dict[str, Any],
        ):
            s_val = float(custom_s) if custom_s is not None and not isinstance(custom_s, bool) and math.isfinite(float(custom_s)) else 0.10
            prof = reg.get(profile_id)
            review = _render_review_summary_html(
                input_count=meta.get("count"),
                mode=mode,
                profile=prof,
                strength=s_val,
                output_format=out_fmt,
                est_seconds=meta.get("est_s"),
                req_bytes=meta.get("req_bytes"),
            )
            return _strength_presets_from_custom(custom_s, mode), review

        strength_num.input(
            fn=_on_custom_strength,
            inputs=[strength_num, mode_radio, profile_dd, output_fmt_dd, validation_meta_state],
            outputs=[strength_selected_md, review_summary_html],
        )

        output_fmt_dd.input(
            fn=lambda fmt, m, p, pr, cs, meta: _render_review_summary_html(
                input_count=meta.get("count"),
                mode=m,
                profile=reg.get(p),
                strength=_current_strength(m, pr, cs),
                output_format=fmt,
                est_seconds=meta.get("est_s"),
                req_bytes=meta.get("req_bytes"),
            ),
            inputs=[
                output_fmt_dd,
                mode_radio,
                profile_dd,
                strength_preset_radio,
                strength_num,
                validation_meta_state,
            ],
            outputs=[review_summary_html],
        )

        def _start_processing(
            confirmed: bool,
            zip_path: str | None,
            staged_job_dir: str,
            mode: str,
            profile_id: str,
            preset: str,
            custom_s: float | None,
            steps: float | None,
            scheduler: str,
            latent_mode: str,
            seed_policy: str,
            job_seed: float | None,
            out_fmt: str,
            jpeg_q: float | None,
            image_policy: str,
            device_ov: str,
            dtype_ov: str,
            batch_ov: float | None,
            offload_ov: str,
            vae_slicing: bool,
            attn_slicing: bool,
            diag_export: bool,
            risky_ov: bool,
            pp_enabled: bool,
            pp_resize: float | None,
            pp_interp: str,
            pp_jpeg: float | None,
            pp_blur: float | None,
            pp_fmt: str,
            cur_settings_dict: dict[str, Any],
            ov: StartupOverview,
        ):
            if not zip_path:
                return "Upload a ZIP dataset first.", staged_job_dir
            if not confirmed:
                return "Check the confirmation box before starting.", staged_job_dir
            cap = ov.capabilities[profile_id]
            if cap.is_blocked and not risky_ov:
                return f"This model cannot run on your hardware: {cap.reason}", staged_job_dir

            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                from launderlab.jobs.manager import generate_job_id

                target_dir = (
                    Path(staged_job_dir)
                    if staged_job_dir
                    else (mgr.workspace_root / generate_job_id())
                )
                offload_val: bool | None = (
                    True if offload_ov == "enabled" else (False if offload_ov == "disabled" else None)
                )
                strength_val = _current_strength(mode, preset, custom_s)
                cfg = JobConfig(
                    input_zip=str(zip_path),
                    output_dir=str(target_dir),
                    profile=profile_id,
                    mode=mode,
                    strength=strength_val,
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
                    jpeg_quality=int(jpeg_q)
                    if jpeg_q is not None and out_fmt in {"jpg", "jpeg", "webp"}
                    else None,
                    postprocess=PostprocessConfig(
                        enabled=bool(pp_enabled),
                        resize_scale=float(pp_resize) if pp_resize is not None else None,
                        resize_interpolation=pp_interp,
                        jpeg_quality=int(pp_jpeg) if pp_jpeg is not None else None,
                        blur_radius=float(pp_blur) if pp_blur is not None else None,
                        output_format=None if pp_fmt == "same" else pp_fmt,
                    ),
                    resume=True,
                    enable_cpu_offload=offload_val,
                    enable_vae_slicing=bool(vae_slicing),
                    enable_attention_slicing=bool(attn_slicing),
                    allow_risky_override=bool(risky_ov),
                    export_diagnostic_diff=bool(diag_export),
                )
                cfg.validate(registry=reg)

                if not (target_dir / "input_manifest.csv").is_file():
                    mgr.create_job(cfg, job_dir=target_dir, copy_input_zip=True)
                    mgr.validate_job(target_dir, system=ov.system)
                else:
                    from launderlab.config import save_job_config

                    save_job_config(cfg, target_dir / "job_config.yaml")

                coordinator.start_background(
                    manager=mgr,
                    job_dir=target_dir,
                    system=ov.system,
                    capability=cap,
                )
                return f"Processing started ({target_dir.name}).", str(target_dir)
            except LaunderLabError as exc:
                return f"Cannot start processing: {exc.user_message}", staged_job_dir
            except Exception as exc:
                return f"Cannot start processing: {exc}", staged_job_dir

        start_btn.click(
            fn=_start_processing,
            inputs=[
                confirm_cb,
                zip_upload,
                current_job_dir_state,
                mode_radio,
                profile_dd,
                strength_preset_radio,
                strength_num,
                steps_num,
                scheduler_dd,
                latent_mode_dd,
                seed_policy_dd,
                job_seed_num,
                output_fmt_dd,
                jpeg_quality_num,
                image_policy_dd,
                device_override_dd,
                dtype_override_dd,
                batch_override_num,
                offload_override_dd,
                vae_slicing_cb,
                attn_slicing_cb,
                diag_export_cb,
                risky_override_cb,
                pp_enabled_cb,
                pp_resize_num,
                pp_interp_dd,
                pp_jpeg_num,
                pp_blur_num,
                pp_fmt_dd,
                settings_state,
                overview_state,
            ],
            outputs=[action_status_tb, current_job_dir_state],
        )

        def _resume_active_or_current(
            job_dir_str: str,
            profile_id: str,
            cur_settings_dict: dict[str, Any],
            ov: StartupOverview,
        ):
            if not job_dir_str:
                return "No job selected to resume."
            cap = ov.capabilities[profile_id]
            if cap.is_blocked:
                return f"Blocked model cannot resume: {cap.reason}"
            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                coordinator.start_background(
                    manager=mgr,
                    job_dir=Path(job_dir_str),
                    system=ov.system,
                    capability=cap,
                )
                return f"Resuming {Path(job_dir_str).name}..."
            except LaunderLabError as exc:
                return exc.user_message

        pause_btn.click(fn=coordinator.request_pause, outputs=[action_status_tb])
        cancel_btn.click(fn=coordinator.request_cancel, outputs=[action_status_tb])
        resume_btn.click(
            fn=_resume_active_or_current,
            inputs=[current_job_dir_state, profile_dd, settings_state, overview_state],
            outputs=[action_status_tb],
        )

        # Background polling timer for live progress & previews
        poll_timer = gr.Timer(value=1.0, active=True)

        def _poll_progress(job_dir_str: str):
            if not job_dir_str:
                return (gr.update(),) * 9
            job_dir = Path(job_dir_str)
            prog_path = job_dir / "progress.json"
            if not prog_path.is_file():
                return (gr.update(),) * 9
            progress = load_progress(prog_path)
            prog_html = _render_progress_html(
                progress.completed_count,
                progress.total_images,
                progress.state,
                progress.current_filename,
                progress.throughput_img_per_s,
                progress.eta_seconds,
                failed=progress.failed_count,
                skipped=progress.skipped_count + progress.resumed_skipped_count,
            )
            prev = progress.last_preview or {}
            orig_p = prev.get("original_path") if prev.get("original_path") and Path(prev["original_path"]).is_file() else None
            laun_p = prev.get("laundered_path") if prev.get("laundered_path") and Path(prev["laundered_path"]).is_file() else None
            diff_p = prev.get("diff_path") if prev.get("diff_path") and Path(prev["diff_path"]).is_file() else None
            meta_txt = ""
            if prev:
                stats = prev.get("diff_stats", {})
                meta_txt = (
                    f"{prev.get('sample_id')} · {prev.get('duration_s')}s · "
                    f"{prev.get('input_dimensions')} -> {prev.get('output_dimensions')} · "
                    f"MAE {stats.get('mae')}"
                )
            zip_ready = bool(progress.final_zip_path and Path(progress.final_zip_path).is_file())
            manifest_path = job_dir / "manifest.csv"
            manifest_ready = manifest_path.is_file()
            log_text = _read_log_tail(job_dir / "logs" / "processing.log")
            status_msg = coordinator.last_error or (
                f"Processing {progress.job_id}..."
                if coordinator.is_running()
                else f"Job {progress.job_id}: {progress.state}"
            )
            return (
                status_msg,
                prog_html,
                orig_p,
                laun_p,
                diff_p,
                meta_txt,
                gr.update(value=progress.final_zip_path, visible=zip_ready),
                gr.update(value=str(manifest_path), visible=manifest_ready),
                log_text,
            )

        poll_timer.tick(
            fn=_poll_progress,
            inputs=[current_job_dir_state],
            outputs=[
                action_status_tb,
                progress_html,
                preview_orig,
                preview_laun,
                preview_diff,
                preview_meta_tb,
                download_zip_btn,
                download_manifest_btn,
                log_box,
            ],
        )

        # ---- Jobs tab handlers ----
        def _refresh_jobs_ui(cur_settings_dict: dict[str, Any], selected_dir: str | None):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            jobs = list_jobs_rich(cur_settings, registry=reg)
            choices = [
                (f"{j['job_id']} · {j['state']} ({j['completed']}/{j['total']})", j["job_dir"])
                for j in jobs
            ]
            chosen = selected_dir if selected_dir and any(j["job_dir"] == selected_dir for j in jobs) else (jobs[0]["job_dir"] if jobs else None)
            chosen_item = next((j for j in jobs if j["job_dir"] == chosen), None)
            zip_p = chosen_item["final_zip_path"] if chosen_item else None
            man_p = chosen_item["manifest_path"] if chosen_item else None
            log_t = (
                _read_log_tail(Path(chosen_item["log_path"]))
                if chosen_item and chosen_item["log_path"]
                else "Select a job to inspect logs."
            )
            return (
                _render_job_cards_html(jobs),
                gr.update(choices=choices, value=chosen),
                gr.update(value=zip_p, visible=bool(zip_p)),
                gr.update(value=man_p, visible=bool(man_p)),
                log_t,
            )

        refresh_jobs_btn.click(
            fn=_refresh_jobs_ui,
            inputs=[settings_state, job_selector_dd],
            outputs=[
                jobs_cards_html,
                job_selector_dd,
                hist_download_zip,
                hist_view_manifest,
                hist_log_tb,
            ],
        )

        jobs_tab.select(
            fn=_refresh_jobs_ui,
            inputs=[settings_state, job_selector_dd],
            outputs=[
                jobs_cards_html,
                job_selector_dd,
                hist_download_zip,
                hist_view_manifest,
                hist_log_tb,
            ],
        )

        job_selector_dd.change(
            fn=lambda jd, s: _refresh_jobs_ui(s, jd),
            inputs=[job_selector_dd, settings_state],
            outputs=[
                jobs_cards_html,
                job_selector_dd,
                hist_download_zip,
                hist_view_manifest,
                hist_log_tb,
            ],
        )

        def _jobs_resume_action(
            job_dir_str: str | None,
            retry_only: bool,
            cur_settings_dict: dict[str, Any],
            ov: StartupOverview,
        ):
            if not job_dir_str:
                return "Select a job first.", gr.update()
            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                from launderlab.config import load_job_config

                jdir = Path(job_dir_str).expanduser().resolve()
                cfg = load_job_config(jdir / "job_config.yaml", registry=reg)
                cap = ov.capabilities[cfg.profile]
                if cap.is_blocked:
                    return f"Model cannot run on current hardware: {cap.reason}", gr.update()
                coordinator.start_background(
                    manager=mgr,
                    job_dir=jdir,
                    system=ov.system,
                    capability=cap,
                    retry_failed_only=retry_only,
                )
                return f"Resumed {jdir.name} in background.", str(jdir)
            except LaunderLabError as exc:
                return exc.user_message, gr.update()

        hist_resume_btn.click(
            fn=lambda jd, s, ov: _jobs_resume_action(jd, False, s, ov),
            inputs=[job_selector_dd, settings_state, overview_state],
            outputs=[hist_status_tb, current_job_dir_state],
        )
        hist_retry_btn.click(
            fn=lambda jd, s, ov: _jobs_resume_action(jd, True, s, ov),
            inputs=[job_selector_dd, settings_state, overview_state],
            outputs=[hist_status_tb, current_job_dir_state],
        )
        hist_open_folder_btn.click(
            fn=lambda jd: open_local_folder(jd) if jd else "Select a job first.",
            inputs=[job_selector_dd],
            outputs=[hist_status_tb],
        )

        def _jobs_package_action(job_dir_str: str | None, cur_settings_dict: dict[str, Any]):
            if not job_dir_str:
                return "Select a job first.", gr.update(), gr.update()
            try:
                cur_settings = AppSettings.from_dict(cur_settings_dict)
                mgr = JobManager(settings=cur_settings, registry=reg)
                jdir = Path(job_dir_str).expanduser().resolve()
                pkg = mgr.package_job(jdir)
                man = jdir / "manifest.csv"
                return (
                    f"Packaged output ZIP ({pkg.image_count} images).",
                    gr.update(value=str(pkg.zip_path), visible=True),
                    gr.update(value=str(man), visible=man.is_file()),
                )
            except LaunderLabError as exc:
                return exc.user_message, gr.update(), gr.update()

        hist_package_btn.click(
            fn=_jobs_package_action,
            inputs=[job_selector_dd, settings_state],
            outputs=[hist_status_tb, hist_download_zip, hist_view_manifest],
        )

        def _jobs_delete_action(job_dir_str: str | None, cur_settings_dict: dict[str, Any]):
            if not job_dir_str:
                return "Select a job first.", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            mgr = JobManager(settings=cur_settings, registry=reg)
            try:
                mgr.delete_job(Path(job_dir_str))
                msg = f"Deleted job {Path(job_dir_str).name}."
            except LaunderLabError as exc:
                msg = exc.user_message
            ref = _refresh_jobs_ui(cur_settings_dict, None)
            return msg, *ref

        hist_delete_btn.click(
            fn=_jobs_delete_action,
            inputs=[job_selector_dd, settings_state],
            outputs=[
                hist_status_tb,
                jobs_cards_html,
                job_selector_dd,
                hist_download_zip,
                hist_view_manifest,
                hist_log_tb,
            ],
        )

        def _jobs_recover_lock(job_dir_str: str | None, cur_settings_dict: dict[str, Any]):
            if not job_dir_str:
                return "Select a job first.", gr.update()
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            mgr = JobManager(settings=cur_settings, registry=reg)
            try:
                ok = mgr.recover_job_lock(Path(job_dir_str))
                msg = "Recovered stale lock." if ok else "No lock present."
            except LaunderLabError as exc:
                msg = exc.user_message
            ref = _refresh_jobs_ui(cur_settings_dict, job_dir_str)
            return msg, ref[0]

        hist_recover_lock_btn.click(
            fn=_jobs_recover_lock,
            inputs=[job_selector_dd, settings_state],
            outputs=[hist_status_tb, jobs_cards_html],
        )

        # ---- Settings tab handlers ----
        def _save_settings(
            data_root_str: str,
            cache_dir_str: str,
            retention: float,
            max_zip: float,
            max_ext: float,
            max_px: float,
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            cur = AppSettings.from_dict(cur_settings_dict)
            paths = resolve_storage_paths(
                data_root=data_root_str or None,
                model_cache_dir=cache_dir_str or None,
            )
            updated = AppSettings(
                data_root=str(paths.data_root),
                model_cache_dir=str(paths.model_cache_dir),
                workspace_dir=str(paths.jobs_dir),
                max_archive_size_mb=int(max_zip),
                max_extracted_size_mb=int(max_ext),
                max_image_pixels=int(max_px),
                temp_retention_hours=int(retention),
                allow_risky_overrides=cur.allow_risky_overrides,
                default_host="127.0.0.1",
                default_port=cur.default_port,
                export_diagnostic_diff=cur.export_diagnostic_diff,
            )
            saved_p = save_app_settings(updated)
            updated_dict = updated.to_dict()
            refreshed = _refresh_overview_bundle(updated_dict, mode, profile_id)
            return updated_dict, f"Settings saved to {saved_p}.", *refreshed

        save_settings_btn.click(
            fn=_save_settings,
            inputs=[
                set_data_root_tb,
                set_cache_dir_tb,
                set_retention_num,
                set_max_zip_num,
                set_max_ext_num,
                set_max_px_num,
                settings_state,
                mode_radio,
                profile_dd,
            ],
            outputs=[settings_state, settings_status_tb, *_overview_outputs],
        )

        open_data_folder_btn.click(
            fn=lambda dr: open_local_folder(dr),
            inputs=[set_data_root_tb],
            outputs=[settings_status_tb],
        )

        def _settings_validate_models(
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            ov = run_startup_checks(settings=cur_settings, registry=reg)
            res = validate_all_cached_models(ov, registry=reg)
            validated = [pid for pid, r in res.items() if r.runtime_validated]
            refreshed = _refresh_overview_bundle(cur_settings_dict, mode, profile_id)
            msg = (
                f"Validated {len(validated)} cached model(s): {', '.join(validated)}"
                if validated
                else "No cached models passed validation yet. Download models first."
            )
            return msg, *refreshed

        settings_validate_models_btn.click(
            fn=_settings_validate_models,
            inputs=[settings_state, mode_radio, profile_dd],
            outputs=[models_action_tb, *_overview_outputs],
        )

        def _settings_download_models(
            bundle_choice: str,
            custom_ids: list[str],
            accepted: bool,
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            if bundle_choice == "custom" and not custom_ids:
                return "Select one or more models to download.", *_refresh_overview_bundle(cur_settings_dict, mode, profile_id)
            if bundle_choice == "custom" and not accepted:
                return (
                    "Please check the upstream model licence acceptance box before downloading.",
                    *_refresh_overview_bundle(cur_settings_dict, mode, profile_id),
                )
            try:
                res = install_recommended_models(
                    bundle_choice=bundle_choice,
                    custom_profiles=custom_ids,
                    accept_licenses=accepted,
                    run_downloads=True,
                    run_validation=True,
                    data_root=cur_settings.data_root,
                    model_cache_dir=cur_settings.model_cache_dir,
                    registry=reg,
                )
                msg = (
                    f"Finished ({len(res.setup_state.validated_profiles)} validated)."
                    if not res.errors
                    else f"Completed with warnings: {res.errors}"
                )
            except LaunderLabError as exc:
                msg = exc.user_message
            return msg, *_refresh_overview_bundle(cur_settings_dict, mode, profile_id)

        settings_download_rec_btn.click(
            fn=lambda s, m, p: _settings_download_models("recommended", [], True, s, m, p),
            inputs=[settings_state, mode_radio, profile_dd],
            outputs=[models_action_tb, *_overview_outputs],
        )
        dl_extra_btn.click(
            fn=lambda c, lic, s, m, p: _settings_download_models("custom", c, lic, s, m, p),
            inputs=[dl_extra_cbg, dl_extra_license_cb, settings_state, mode_radio, profile_dd],
            outputs=[models_action_tb, *_overview_outputs],
        )

        def _settings_remove_model(
            target_pid: str,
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
                _removed, msg = delete_cached_model(
                    reg.get(target_pid),
                    model_cache_dir=paths.model_cache_dir,
                    state_path=paths.model_state_path,
                    models_dir=paths.models_dir,
                )
            except LaunderLabError as exc:
                msg = exc.user_message
            return msg, *_refresh_overview_bundle(cur_settings_dict, mode, profile_id)

        rm_model_btn.click(
            fn=_settings_remove_model,
            inputs=[rm_model_dd, settings_state, mode_radio, profile_dd],
            outputs=[models_action_tb, *_overview_outputs],
        )

        def _format_transfer_rows(rows: list[BundleImportProfileResult]) -> list[list[Any]]:
            return [
                [
                    row.profile_id,
                    row.model_id,
                    row.revision[:12] if row.revision else "-",
                    "Pass" if row.files_verified else "Fail",
                    "Loaded" if row.loadable else ("Skipped" if not row.hardware_compatible else "Failed"),
                    "Compatible" if row.hardware_compatible else f"Incompatible ({row.hardware_status})",
                    "Pass" if row.dry_run_passed else ("Skipped" if row.dry_run_skipped else "Fail"),
                    row.final_status,
                    row.reason,
                ]
                for row in rows
            ]

        def _resolve_bundle_input(uploaded_file: Any, manual_path: str) -> str:
            if uploaded_file is not None:
                if hasattr(uploaded_file, "name"):
                    return str(uploaded_file.name)
                return str(uploaded_file)
            return str(manual_path or "").strip()

        def _settings_verify_cached_offline(
            allow_pickle: bool,
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            try:
                ver_res = verify_cached_models(
                    data_root=cur_settings.data_root,
                    model_cache_dir=cur_settings.model_cache_dir,
                    run_dry_run=True,
                    allow_pickle_weights=bool(allow_pickle),
                    registry=reg,
                )
                md = (
                    f"**Offline cache verification complete.**  \n"
                    f"Destination cache: `{ver_res.destination_cache_dir}`  \n"
                    f"No internet connection was used."
                )
                if ver_res.errors:
                    md += "\n\n**Issues detected:**\n" + "\n".join(
                        f"- {err}" for err in ver_res.errors
                    )
                status = (
                    f"Offline verification finished ({len(ver_res.included_profiles)} cached profile(s))."
                )
                rows = _format_transfer_rows(ver_res.results)
            except LaunderLabError as exc:
                md = f"**Verification failed:** {exc.user_message}"
                status = exc.user_message
                rows = []
            except Exception:
                md = "**Verification failed:** Unexpected error while inspecting cached files."
                status = "Offline verification failed cleanly."
                rows = []
            return status, md, rows, *_refresh_overview_bundle(cur_settings_dict, mode, profile_id)

        verify_cached_offline_btn.click(
            fn=_settings_verify_cached_offline,
            inputs=[transfer_allow_pickle_cb, settings_state, mode_radio, profile_dd],
            outputs=[models_action_tb, transfer_result_md, transfer_results_df, *_overview_outputs],
        )

        def _settings_check_export_plan(
            selected_profiles: list[str],
            dest_path: str,
            allow_pickle: bool,
            cur_settings_dict: dict[str, Any],
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            if not selected_profiles:
                return "Select one or more validated profiles to export."
            try:
                plan = plan_model_export(
                    selected_profiles,
                    dest_path or str(Path(cur_settings.data_root) / "outputs" / "launderlab_models_bundle.tar.zst"),
                    data_root=cur_settings.data_root,
                    model_cache_dir=cur_settings.model_cache_dir,
                    require_validated=True,
                    allow_pickle_weights=bool(allow_pickle),
                    registry=reg,
                )
                lines = [
                    f"**Ready to export `{len(plan.items)}` profile(s)** (`{plan.archive_format}`)",
                    f"- Source cache: `{plan.source_cache_dir}`",
                    f"- Destination: `{plan.destination_path}`",
                    f"- Payload size: **{plan.total_payload_bytes / (1024**3):.2f} GB** ({plan.total_files} files)",
                    f"- Available disk space: **{plan.available_disk_bytes / (1024**3):.2f} GB**",
                ]
                if plan.warnings:
                    lines.extend(f"- Warning: {w}" for w in plan.warnings)
                return "  \n".join(lines)
            except LaunderLabError as exc:
                return f"**Cannot export yet:** {exc.user_message}"
            except Exception:
                return "**Cannot export yet:** Check the selected profiles and destination path."

        export_estimate_btn.click(
            fn=_settings_check_export_plan,
            inputs=[export_profiles_cbg, export_dest_tb, transfer_allow_pickle_cb, settings_state],
            outputs=[export_plan_md],
        )

        def _settings_export_bundle(
            selected_profiles: list[str],
            dest_path: str,
            allow_pickle: bool,
            cur_settings_dict: dict[str, Any],
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            if not selected_profiles:
                msg = "Select at least one validated profile before exporting."
                return msg, msg, gr.update(visible=False)
            try:
                res = export_model_bundle(
                    selected_profiles,
                    dest_path,
                    data_root=cur_settings.data_root,
                    model_cache_dir=cur_settings.model_cache_dir,
                    require_validated=True,
                    auto_confirm=True,
                    allow_pickle_weights=bool(allow_pickle),
                    registry=reg,
                )
                plan_md = (
                    f"**Export complete.**  \n"
                    f"- Archive: `{res.archive_path}` ({res.archive_size_bytes / (1024**3):.2f} GB, `{res.archive_format}`)  \n"
                    f"- SHA-256: `{res.archive_sha256}`  \n"
                    f"- Files: {res.total_files}"
                )
                return (
                    f"Exported portable bundle to {res.archive_path}",
                    plan_md,
                    gr.update(value=res.archive_path, visible=True),
                )
            except LaunderLabError as exc:
                return exc.user_message, f"**Export blocked:** {exc.user_message}", gr.update(visible=False)
            except Exception:
                msg = "Export failed cleanly; check destination permissions and disk space."
                return msg, f"**Export failed:** {msg}", gr.update(visible=False)

        export_bundle_btn.click(
            fn=_settings_export_bundle,
            inputs=[export_profiles_cbg, export_dest_tb, transfer_allow_pickle_cb, settings_state],
            outputs=[models_action_tb, export_plan_md, export_download_file],
        )

        def _settings_verify_bundle_archive(
            uploaded_file: Any,
            manual_path: str,
            allow_pickle: bool,
            cur_settings_dict: dict[str, Any],
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            target = _resolve_bundle_input(uploaded_file, manual_path)
            if not target:
                msg = "Upload a bundle archive or enter its file path first."
                return msg, f"**{msg}**", []
            try:
                ver = verify_model_bundle(
                    target,
                    data_root=cur_settings.data_root,
                    model_cache_dir=cur_settings.model_cache_dir,
                    allow_pickle_weights=bool(allow_pickle),
                    registry=reg,
                )
                paths = resolve_storage_paths(
                    data_root=cur_settings.data_root,
                    model_cache_dir=cur_settings.model_cache_dir,
                )
                md = (
                    f"**This bundle is valid.**  \n"
                    f"No internet connection is required.  \n"
                    f"The selected models will be copied into:  \n"
                    f"`{paths.model_cache_dir}`  \n"
                    f"- Included profiles: {', '.join(ver.included_profiles)}  \n"
                    f"- Verified files: {ver.file_count}  \n"
                    f"- Archive SHA-256: `{ver.archive_sha256}`"
                )
                return f"Bundle verified ({ver.file_count} files).", md, _format_transfer_rows(ver.results)
            except LaunderLabError as exc:
                return exc.user_message, f"**Bundle verification failed:** {exc.user_message}", []
            except Exception:
                msg = "Archive could not be verified. Confirm the file is a valid LaunderLab model bundle."
                return msg, f"**Bundle verification failed:** {msg}", []

        verify_bundle_btn.click(
            fn=_settings_verify_bundle_archive,
            inputs=[import_bundle_file, import_bundle_path_tb, transfer_allow_pickle_cb, settings_state],
            outputs=[models_action_tb, transfer_result_md, transfer_results_df],
        )

        def _settings_import_bundle(
            uploaded_file: Any,
            manual_path: str,
            conflict_policy: str,
            run_dry_run: bool,
            allow_pickle: bool,
            cur_settings_dict: dict[str, Any],
            mode: str,
            profile_id: str,
        ):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            target = _resolve_bundle_input(uploaded_file, manual_path)
            if not target:
                msg = "Upload a bundle archive or enter its file path first."
                return (
                    msg,
                    f"**{msg}**",
                    [],
                    *_refresh_overview_bundle(cur_settings_dict, mode, profile_id),
                )
            try:
                imp = import_model_bundle(
                    target,
                    data_root=cur_settings.data_root,
                    model_cache_dir=cur_settings.model_cache_dir,
                    conflict_policy=conflict_policy,
                    run_dry_run=bool(run_dry_run),
                    allow_pickle_weights=bool(allow_pickle),
                    registry=reg,
                )
                lines = [
                    "**This bundle is valid. Offline model import complete.**",
                    "No internet connection is required.",
                    f"The selected models were copied into: `{imp.destination_cache_dir}`",
                    f"- Included profiles: {', '.join(imp.included_profiles)}",
                    f"- Files installed & verified: {imp.file_count}",
                    f"- Hardware: {imp.hardware_gpu or 'CPU-only'} ({imp.hardware_vram_gb or 0.0} GB VRAM)",
                ]
                if imp.warnings:
                    lines.extend(f"- Note: {w}" for w in imp.warnings)
                md = "  \n".join(lines)
                status = (
                    f"Imported {len(imp.included_profiles)} profile(s) offline into {imp.destination_cache_dir}."
                )
                rows = _format_transfer_rows(imp.results)
            except LaunderLabError as exc:
                status = exc.user_message
                md = f"**Offline import failed (existing cache preserved):** {exc.user_message}"
                rows = []
            except Exception:
                status = "Offline import failed cleanly; existing cache preserved."
                md = f"**Offline import failed:** {status}"
                rows = []
            return status, md, rows, *_refresh_overview_bundle(cur_settings_dict, mode, profile_id)

        import_bundle_btn.click(
            fn=_settings_import_bundle,
            inputs=[
                import_bundle_file,
                import_bundle_path_tb,
                import_conflict_dd,
                import_dry_run_cb,
                transfer_allow_pickle_cb,
                settings_state,
                mode_radio,
                profile_dd,
            ],
            outputs=[models_action_tb, transfer_result_md, transfer_results_df, *_overview_outputs],
        )

        run_hw_check_btn.click(
            fn=lambda s, m, p: _refresh_overview_bundle(s, m, p),
            inputs=[settings_state, mode_radio, profile_dd],
            outputs=_overview_outputs,
        )

        def _clear_tmp(cur_settings_dict: dict[str, Any]):
            cur_settings = AppSettings.from_dict(cur_settings_dict)
            paths = resolve_storage_paths(
                data_root=cur_settings.data_root,
                model_cache_dir=cur_settings.model_cache_dir,
            )
            count = cleanup_tmp_dir(paths, retention_hours=cur_settings.temp_retention_hours)
            return f"Cleared {count} temporary item(s)."

        clear_tmp_btn.click(
            fn=_clear_tmp, inputs=[settings_state], outputs=[danger_status_tb]
        )

        def _reset_data(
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
                msg = f"Application data reset ({res['deleted_count']} path(s) removed)."
            except LaunderLabError as exc:
                msg = exc.user_message
            refreshed = _refresh_overview_bundle(cur_settings_dict, mode, profile_id)
            jobs_ref = _refresh_jobs_ui(cur_settings_dict, None)
            return "", msg, *refreshed, *jobs_ref

        reset_app_btn.click(
            fn=_reset_data,
            inputs=[
                reset_confirm_tb,
                reset_keep_models_cb,
                settings_state,
                mode_radio,
                profile_dd,
            ],
            outputs=[
                reset_confirm_tb,
                danger_status_tb,
                *_overview_outputs,
                jobs_cards_html,
                job_selector_dd,
                hist_download_zip,
                hist_view_manifest,
                hist_log_tb,
            ],
        )

        # Keep table builder reference accessible cleanly
        _ = build_model_readiness_table

    assert isinstance(demo, gr.Blocks)
    return demo


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower()
    if normalized in {"localhost", "localhost.localdomain"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def launch_app(
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    prevent_thread_lock: bool = False,
    open_browser: bool = False,
    data_root: str | None = None,
    cache_dir: str | None = None,
    allow_lan: bool = False,
    auth_token: str | None = None,
    no_auth: bool = False,
) -> tuple[Any, str, str]:
    """Launch the local Gradio interface (127.0.0.1 by default, share=False)."""
    import socket
    import sys

    is_loopback = _is_loopback_host(server_name)
    if not is_loopback and not allow_lan:
        raise LaunderLabError(
            f"Refusing to bind non-loopback host '{server_name}' without --insecure-lan. "
            "LaunderLab manages local datasets and model weights and defaults to 127.0.0.1 only."
        )
    if not is_loopback and no_auth:
        raise LaunderLabError(
            "Refusing --no-auth with a non-loopback host. Per-session authentication is required "
            "whenever the UI is reachable beyond localhost."
        )

    auth_tuple: tuple[str, str] | None = None
    if not no_auth:
        resolved_token = (
            (auth_token or "").strip()
            or os.environ.get("LAUNDERLAB_UI_TOKEN", "").strip()
            or secrets.token_urlsafe(16)
        )
        auth_tuple = ("launderlab", resolved_token)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((server_name, server_port))
        except OSError as exc:
            raise LaunderLabError(
                f"Port {server_port} on {server_name} is already in use. "
                f"Try another port (e.g. ./start.sh --port {server_port + 1}) or close the existing LaunderLab window."
            ) from exc

    settings = load_app_settings()
    if data_root:
        settings.data_root = str(Path(data_root).expanduser().resolve())
        settings.workspace_dir = str(Path(settings.data_root) / "jobs")
    if cache_dir:
        settings.model_cache_dir = str(Path(cache_dir).expanduser().resolve())
    paths = resolve_storage_paths(
        data_root=settings.data_root,
        model_cache_dir=settings.model_cache_dir,
    )
    ws_path = str(Path(settings.workspace_dir).expanduser().resolve())
    Path(ws_path).mkdir(parents=True, exist_ok=True)
    app = build_app(settings=settings)

    if not is_loopback:
        print(
            f"WARNING: Binding LaunderLab UI to non-loopback host '{server_name}' (--insecure-lan).",
            file=sys.stderr,
            flush=True,
        )
    if auth_tuple is not None:
        print(
            "\n============================================================\n"
            "LaunderLab Local UI Authentication\n"
            f"  URL:      http://{server_name}:{server_port}\n"
            f"  Username: {auth_tuple[0]}\n"
            f"  Password: {auth_tuple[1]}\n"
            "(Use --no-auth on loopback if you prefer no login prompt.)\n"
            "============================================================\n",
            flush=True,
        )

    return app.launch(
        server_name=server_name,
        server_port=server_port,
        share=False,
        auth=auth_tuple,
        inbrowser=open_browser,
        prevent_thread_lock=prevent_thread_lock,
        allowed_paths=[ws_path, str(paths.data_root)],
        theme=UI_THEME,
        css=CUSTOM_CSS,
    )
