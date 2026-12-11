"""Domain-specific exceptions with actionable user-facing messages."""

from __future__ import annotations


class LaunderLabError(Exception):
    """Base exception for all LaunderLab errors."""

    def __init__(self, message: str, *, details: str | None = None) -> None:
        super().__init__(message)
        self.user_message = message
        self.details = details


class ConfigValidationError(LaunderLabError):
    """Raised when a job configuration or parameter fails validation."""


class ArchiveSafetyError(LaunderLabError):
    """Raised when an input ZIP fails security or structural checks."""


class IncompatibleFilenameError(ArchiveSafetyError):
    """Raised when a ZIP entry uses Windows-illegal characters or reserved device names."""


class InsufficientDiskSpaceError(LaunderLabError):
    """Raised when free disk space is insufficient for extraction or outputs."""


class HardwareBlockedError(LaunderLabError):
    """Raised when the selected model profile is blocked on current hardware."""


class ModelLoadError(LaunderLabError):
    """Raised when loading or downloading model weights fails."""


class OutOfMemoryError(LaunderLabError):
    """Raised when GPU or system memory is exhausted."""


class ImageValidationError(LaunderLabError):
    """Raised when an individual input or output image fails validation."""


class JobStateError(LaunderLabError):
    """Raised on invalid job lifecycle operations or corrupted state files."""


class ResourceLockedError(LaunderLabError):
    """Raised when another active LaunderLab process holds a lock on a job or model download."""


class SetupError(LaunderLabError):
    """Raised when first-run setup, model download, or persistent storage initialization fails."""
