"""High-level JobManager service API shared by CLI, Gradio UI, and future interfaces."""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from launderlab.config import (
    AppSettings,
    JobConfig,
    load_app_settings,
    load_job_config,
    save_job_config,
)
from launderlab.dataset.validator import (
    DatasetValidationReport,
    InputImageRecord,
    load_input_manifest,
    save_input_manifest,
    validate_zip_dataset,
)
from launderlab.errors import JobStateError
from launderlab.hardware.capability import CapabilityResult, evaluate_profile_capability
from launderlab.hardware.detector import SystemCapabilities, detect_system_capabilities
from launderlab.jobs.checkpoint import load_progress, save_progress_atomic, write_json_atomic
from launderlab.jobs.processor import JobControl, ProgressEvent, process_dataset_job
from launderlab.jobs.state import JobProgress
from launderlab.logging_config import close_job_logger, create_job_logger
from launderlab.models.registry import ModelRegistry, load_model_registry
from launderlab.packaging.output_zip import PackageVerificationResult, package_job_output
from launderlab.storage.locks import ResourceLock, inspect_lock


def generate_job_id() -> str:
    """Create a timestamped unique job identifier."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"job_{stamp}_{suffix}"


class JobManager:
    """Stateless-friendly orchestrator for workspace job directories."""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.settings = settings or load_app_settings()
        self.registry = registry or load_model_registry()

    @property
    def workspace_root(self) -> Path:
        root = Path(self.settings.workspace_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def create_job(
        self,
        config: JobConfig,
        *,
        job_dir: Path | None = None,
        copy_input_zip: bool = False,
        overwrite_existing: bool = False,
    ) -> tuple[Path, JobProgress]:
        """Initialize a new isolated job directory and initial state."""
        config.validate(registry=self.registry)
        target_dir = (job_dir or Path(config.output_dir)).expanduser().resolve()
        if target_dir.exists() and (target_dir / "progress.json").exists() and not overwrite_existing:
            raise JobStateError(
                f"Job directory already contains an initialized job ('{target_dir}'). "
                f"Use 'launderlab resume --job-dir {target_dir}' to continue it or choose a new output directory."
            )

        job_id = target_dir.name if target_dir.name.startswith("job_") else generate_job_id()
        for sub in ("input", "extracted", "outputs/images", "outputs/raw_images", "outputs/previews", "logs"):
            (target_dir / sub).mkdir(parents=True, exist_ok=True)

        if copy_input_zip:
            src_zip = Path(config.input_zip).expanduser().resolve()
            if src_zip.is_file():
                dst_zip = target_dir / "input" / src_zip.name
                if src_zip != dst_zip:
                    shutil.copy2(src_zip, dst_zip)
                    config.input_zip = str(dst_zip)

        config.output_dir = str(target_dir)
        save_job_config(config, target_dir / "job_config.yaml")

        progress = JobProgress(job_id=job_id, state="created")
        progress.state_transitions.append(
            {"from": "none", "to": "created", "timestamp": progress.created_at, "reason": "Job directory created"}
        )
        save_progress_atomic(progress, target_dir / "progress.json")
        return target_dir, progress

    def validate_job(
        self,
        job_dir: Path,
        *,
        system: SystemCapabilities | None = None,
    ) -> tuple[DatasetValidationReport, JobProgress]:
        """Extract input ZIP safely, validate images, and persist validation report."""
        job_dir = job_dir.resolve()
        config = load_job_config(job_dir / "job_config.yaml", registry=self.registry)
        profile = self.registry.get(config.profile)
        progress = load_progress(job_dir / "progress.json")

        sys_info = system or detect_system_capabilities(
            workspace_dir=job_dir.parent,
            registry=self.registry,
            hub_cache_dir=Path(self.settings.model_cache_dir).expanduser(),
        )
        cap = evaluate_profile_capability(profile, sys_info)

        report = validate_zip_dataset(
            Path(config.input_zip).expanduser().resolve(),
            job_dir / "extracted",
            profile=profile,
            image_policy=config.image_policy,
            output_format=config.output_format,
            max_archive_size_mb=self.settings.max_archive_size_mb,
            max_extracted_size_mb=self.settings.max_extracted_size_mb,
            max_image_pixels=self.settings.max_image_pixels,
            device=cap.recommended_device,
            strength=config.strength,
            inference_steps=config.inference_steps,
        )

        save_input_manifest(report.valid_records, job_dir / "input_manifest.csv")
        write_json_atomic(job_dir / "validation_report.json", report.to_dict(include_records=False))

        progress.total_images = report.supported_count
        progress.skipped_count = report.skipped_count + report.corrupted_count
        progress.validation_summary = report.to_dict(include_records=False)
        if progress.state == "created":
            progress.transition("validated", reason="Input ZIP validated")
            progress.transition("waiting_for_confirmation", reason="Awaiting user confirmation")
        save_progress_atomic(progress, job_dir / "progress.json")
        return report, progress

    def run_job(
        self,
        job_dir: Path,
        *,
        system: SystemCapabilities | None = None,
        capability: CapabilityResult | None = None,
        control: JobControl | None = None,
        runner_override: Any | None = None,
        progress_callback: Callable[[ProgressEvent], None] | None = None,
        retry_failed_only: bool = False,
        auto_package: bool = True,
    ) -> tuple[JobProgress, PackageVerificationResult | None]:
        """Start or resume a validated job directory."""
        job_dir = job_dir.resolve()
        config = load_job_config(job_dir / "job_config.yaml", registry=self.registry)
        profile = self.registry.get(config.profile)
        progress = load_progress(job_dir / "progress.json")

        input_manifest_path = job_dir / "input_manifest.csv"
        if not input_manifest_path.is_file():
            raise JobStateError(
                f"Job '{progress.job_id}' has not been validated yet (missing input_manifest.csv)."
            )
        records: list[InputImageRecord] = load_input_manifest(input_manifest_path)

        logger = create_job_logger(progress.job_id, job_dir / "logs" / "processing.log")
        pkg_result: PackageVerificationResult | None = None
        try:
            updated = process_dataset_job(
                job_dir=job_dir,
                config=config,
                profile=profile,
                input_records=records,
                progress=progress,
                logger=logger,
                system=system,
                capability=capability,
                control=control,
                runner_override=runner_override,
                progress_callback=progress_callback,
                retry_failed_only=retry_failed_only,
                model_cache_dir=self.settings.model_cache_dir,
            )
            if (
                auto_package
                and updated.state in {"completed", "completed_with_errors"}
                and updated.completed_count > 0
            ):
                pkg_result = package_job_output(job_dir, registry=self.registry)
                updated.final_zip_path = str(pkg_result.zip_path)
                save_progress_atomic(updated, job_dir / "progress.json")
                logger.info("Packaged verified output ZIP: %s", pkg_result.zip_path)
            return updated, pkg_result
        finally:
            close_job_logger(logger)

    def package_job(self, job_dir: Path, output_zip: Path | None = None) -> PackageVerificationResult:
        """Package completed outputs from a job directory into laundered_dataset.zip."""
        job_dir = job_dir.resolve()
        pkg = package_job_output(job_dir, output_zip_path=output_zip, registry=self.registry)
        progress = load_progress(job_dir / "progress.json")
        progress.final_zip_path = str(pkg.zip_path)
        save_progress_atomic(progress, job_dir / "progress.json")
        return pkg

    def list_jobs(self) -> list[dict[str, Any]]:
        """Enumerate job directories under the configured workspace root."""
        jobs: list[dict[str, Any]] = []
        if not self.workspace_root.is_dir():
            return jobs
        for entry in sorted(self.workspace_root.iterdir(), reverse=True):
            progress_path = entry / "progress.json"
            config_path = entry / "job_config.yaml"
            if not (entry.is_dir() and progress_path.is_file()):
                continue
            try:
                progress = load_progress(progress_path)
                cfg = load_job_config(config_path, registry=self.registry) if config_path.is_file() else None
                lock_info = inspect_lock(entry / ".lock")
                jobs.append(
                    {
                        "job_id": progress.job_id,
                        "job_dir": str(entry),
                        "state": progress.state,
                        "profile": cfg.profile if cfg else "unknown",
                        "mode": cfg.mode if cfg else "unknown",
                        "strength": cfg.strength if cfg else None,
                        "completed": progress.completed_count,
                        "failed": progress.failed_count,
                        "total": progress.total_images,
                        "updated_at": progress.updated_at,
                        "final_zip_path": progress.final_zip_path,
                        "locked": lock_info is not None,
                        "lock_alive": lock_info.is_pid_alive() if lock_info else False,
                    }
                )
            except Exception:
                continue
        return jobs

    def delete_job(self, job_dir: Path) -> None:
        """Delete a job directory after verifying no active process holds its lock."""
        target = job_dir.expanduser().resolve()
        lock_info = inspect_lock(target / ".lock")
        if lock_info is not None and lock_info.is_pid_alive():
            raise JobStateError(
                f"Cannot delete job '{target.name}' while locked by running PID {lock_info.pid}."
            )
        if target.is_dir():
            shutil.rmtree(target)

    def recover_job_lock(self, job_dir: Path) -> bool:
        """Recover a stale lock left behind by a crashed process."""
        target = job_dir.expanduser().resolve()
        return ResourceLock.recover_stale_lock(target / ".lock", force=False)
