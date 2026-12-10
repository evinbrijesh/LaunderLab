"""First-run setup wizard, bundle recommendation, model downloader, and cache validation."""

from launderlab.setup.downloader import (
    DownloadResult,
    download_profile_weights,
    verify_required_model_files,
)
from launderlab.setup.first_run import SetupExecutionResult, execute_setup_wizard
from launderlab.setup.licence import LicenseInfo, get_license_table, validate_license_acceptance
from launderlab.setup.model_cache import ModelReadinessRow, build_model_readiness_table
from launderlab.setup.setup_state import (
    SetupState,
    hardware_signature_changed,
    load_setup_state,
    save_setup_state,
)
from launderlab.setup.wizard import (
    BundleRecommendation,
    CudaCheckResult,
    recommend_model_bundle,
    run_cuda_smoke_check,
    validate_downloaded_profile,
)

__all__ = [
    "BundleRecommendation",
    "CudaCheckResult",
    "DownloadResult",
    "LicenseInfo",
    "ModelReadinessRow",
    "SetupExecutionResult",
    "SetupState",
    "build_model_readiness_table",
    "download_profile_weights",
    "execute_setup_wizard",
    "get_license_table",
    "hardware_signature_changed",
    "load_setup_state",
    "recommend_model_bundle",
    "run_cuda_smoke_check",
    "save_setup_state",
    "validate_downloaded_profile",
    "validate_license_acceptance",
    "verify_required_model_files",
]
