"""First-run setup wizard, bundle recommendation, model downloader, and cache validation."""

from launderlab.setup.downloader import (
    DownloadResult,
    download_profile_weights,
    verify_required_model_files,
)
from launderlab.setup.first_run import SetupExecutionResult, execute_setup_wizard
from launderlab.setup.licence import LicenseInfo, get_license_table, validate_license_acceptance
from launderlab.setup.model_cache import ModelReadinessRow, build_model_readiness_table
from launderlab.setup.offline_bundle import (
    BundleExportPlan,
    BundleExportResult,
    BundleImportProfileResult,
    BundleImportResult,
    BundleManifest,
    BundleProfileEntry,
    BundleVerifyResult,
    export_model_bundle,
    import_model_bundle,
    offline_hf_environment,
    plan_model_export,
    verify_cached_models,
    verify_model_bundle,
)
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
    "BundleExportPlan",
    "BundleExportResult",
    "BundleImportProfileResult",
    "BundleImportResult",
    "BundleManifest",
    "BundleProfileEntry",
    "BundleRecommendation",
    "BundleVerifyResult",
    "CudaCheckResult",
    "DownloadResult",
    "LicenseInfo",
    "ModelReadinessRow",
    "SetupExecutionResult",
    "SetupState",
    "build_model_readiness_table",
    "download_profile_weights",
    "execute_setup_wizard",
    "export_model_bundle",
    "get_license_table",
    "hardware_signature_changed",
    "import_model_bundle",
    "load_setup_state",
    "offline_hf_environment",
    "plan_model_export",
    "recommend_model_bundle",
    "run_cuda_smoke_check",
    "save_setup_state",
    "validate_downloaded_profile",
    "validate_license_acceptance",
    "verify_cached_models",
    "verify_model_bundle",
    "verify_required_model_files",
]
