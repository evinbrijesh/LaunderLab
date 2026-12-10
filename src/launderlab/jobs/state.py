"""Job lifecycle states, allowed transitions, and progress schema."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from launderlab.errors import JobStateError

JOB_STATES = (
    "created",
    "validated",
    "waiting_for_confirmation",
    "running",
    "paused",
    "completed",
    "completed_with_errors",
    "cancelled",
    "failed",
)

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "created": {"validated", "failed", "cancelled"},
    "validated": {"waiting_for_confirmation", "running", "failed", "cancelled"},
    "waiting_for_confirmation": {"running", "failed", "cancelled"},
    "running": {"running", "paused", "completed", "completed_with_errors", "cancelled", "failed"},
    "paused": {"running", "cancelled", "failed", "completed", "completed_with_errors"},
    "completed": {"running"},
    "completed_with_errors": {"running", "completed", "cancelled"},
    "cancelled": {"running", "completed", "completed_with_errors"},
    "failed": {"running", "cancelled"},
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class JobProgress:
    """Persistent job progress and state transition history."""

    job_id: str
    state: str = "created"
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    total_images: int = 0
    completed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    cancelled_count: int = 0
    resumed_skipped_count: int = 0
    current_sample_id: str | None = None
    current_filename: str | None = None
    throughput_img_per_s: float = 0.0
    eta_seconds: float | None = None
    elapsed_seconds: float = 0.0
    completed_samples: list[str] = field(default_factory=list)
    failed_samples: dict[str, dict[str, Any]] = field(default_factory=dict)
    state_transitions: list[dict[str, str]] = field(default_factory=list)
    hardware_summary: dict[str, Any] = field(default_factory=dict)
    validation_summary: dict[str, Any] = field(default_factory=dict)
    last_preview: dict[str, Any] | None = None
    final_zip_path: str | None = None
    error_message: str | None = None

    def transition(self, next_state: str, reason: str = "") -> None:
        if next_state not in JOB_STATES:
            raise JobStateError(f"Unknown job state '{next_state}'.")
        if next_state != self.state and next_state not in ALLOWED_TRANSITIONS.get(self.state, set()):
            raise JobStateError(
                f"Invalid job state transition from '{self.state}' to '{next_state}'."
            )
        prev = self.state
        self.state = next_state
        now = utc_now()
        self.updated_at = now
        self.state_transitions.append(
            {
                "from": prev,
                "to": next_state,
                "timestamp": now,
                "reason": reason,
            }
        )

    @property
    def remaining_count(self) -> int:
        done = len(set(self.completed_samples)) + len(self.failed_samples)
        return max(0, self.total_images - done)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["remaining_count"] = self.remaining_count
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobProgress:
        return cls(
            job_id=str(data["job_id"]),
            state=str(data.get("state", "created")),
            created_at=str(data.get("created_at", utc_now())),
            updated_at=str(data.get("updated_at", utc_now())),
            total_images=int(data.get("total_images", 0)),
            completed_count=int(data.get("completed_count", 0)),
            failed_count=int(data.get("failed_count", 0)),
            skipped_count=int(data.get("skipped_count", 0)),
            cancelled_count=int(data.get("cancelled_count", 0)),
            resumed_skipped_count=int(data.get("resumed_skipped_count", 0)),
            current_sample_id=data.get("current_sample_id"),
            current_filename=data.get("current_filename"),
            throughput_img_per_s=float(data.get("throughput_img_per_s", 0.0)),
            eta_seconds=float(data["eta_seconds"])
            if data.get("eta_seconds") is not None
            else None,
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
            completed_samples=list(data.get("completed_samples") or []),
            failed_samples=dict(data.get("failed_samples") or {}),
            state_transitions=list(data.get("state_transitions") or []),
            hardware_summary=dict(data.get("hardware_summary") or {}),
            validation_summary=dict(data.get("validation_summary") or {}),
            last_preview=data.get("last_preview"),
            final_zip_path=data.get("final_zip_path"),
            error_message=data.get("error_message"),
        )
