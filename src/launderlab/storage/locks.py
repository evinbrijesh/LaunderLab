"""Lock files to protect jobs and model downloads against concurrent process corruption."""

from __future__ import annotations

import json
import os
import socket
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

import psutil

from launderlab.errors import ResourceLockedError


@dataclass(frozen=True)
class LockInfo:
    """Metadata stored inside a `.lock` or `.download.lock` file."""

    resource: str
    pid: int
    hostname: str
    created_at: str
    owner: str = "launderlab"

    @property
    def age_seconds(self) -> float:
        try:
            created = datetime.fromisoformat(self.created_at)
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            return max(0.0, (datetime.now(UTC) - created).total_seconds())
        except Exception:
            return 0.0

    def is_pid_alive(self) -> bool:
        if self.hostname != socket.gethostname():
            return True  # Treat locks from other hosts conservatively as active.
        try:
            return bool(psutil.pid_exists(self.pid))
        except Exception:
            return True

    def to_dict(self) -> dict:
        return asdict(self)


def inspect_lock(lock_path: Path) -> LockInfo | None:
    """Read lock metadata if a lock file currently exists."""
    if not lock_path.is_file():
        return None
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
        return LockInfo(
            resource=str(raw.get("resource", lock_path.name)),
            pid=int(raw.get("pid", -1)),
            hostname=str(raw.get("hostname", "")),
            created_at=str(raw.get("created_at", "")),
            owner=str(raw.get("owner", "launderlab")),
        )
    except Exception:
        return LockInfo(
            resource=lock_path.name,
            pid=-1,
            hostname=socket.gethostname(),
            created_at="",
        )


class ResourceLock:
    """Exclusive filesystem lock preventing simultaneous access to jobs or downloads."""

    def __init__(
        self,
        lock_path: Path,
        *,
        resource: str,
        owner: str = "launderlab",
        recover_stale: bool = False,
    ) -> None:
        self.lock_path = lock_path
        self.resource = resource
        self.owner = owner
        self.recover_stale = recover_stale
        self._acquired = False

    def acquire(self) -> None:
        """Atomically create lock file or raise actionable ResourceLockedError."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        info = LockInfo(
            resource=self.resource,
            pid=os.getpid(),
            hostname=socket.gethostname(),
            created_at=datetime.now(UTC).isoformat(),
            owner=self.owner,
        )
        payload = json.dumps(info.to_dict(), indent=2).encode("utf-8")

        try:
            fd = os.open(
                str(self.lock_path),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o644,
            )
        except FileExistsError as exc:
            existing = inspect_lock(self.lock_path)
            if existing is not None and not existing.is_pid_alive():
                if self.recover_stale:
                    self.lock_path.unlink(missing_ok=True)
                    fd = os.open(
                        str(self.lock_path),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        0o644,
                    )
                else:
                    raise ResourceLockedError(
                        f"Resource '{self.resource}' has a stale lock from crashed PID {existing.pid} "
                        f"(created {existing.created_at}, age {int(existing.age_seconds)}s) at {self.lock_path}. "
                        "Use explicit lock recovery after verifying no other LaunderLab process is running."
                    ) from exc
            else:
                holder = (
                    f"PID {existing.pid} on {existing.hostname} since {existing.created_at}"
                    if existing
                    else "another process"
                )
                raise ResourceLockedError(
                    f"Another LaunderLab process is currently using '{self.resource}' ({holder}). "
                    f"Lock file: {self.lock_path}"
                ) from exc

        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._acquired = True

    def release(self) -> None:
        """Remove lock file if held by this instance."""
        if not self._acquired:
            return
        try:
            existing = inspect_lock(self.lock_path)
            if existing is None or existing.pid == os.getpid():
                self.lock_path.unlink(missing_ok=True)
        finally:
            self._acquired = False

    @staticmethod
    def recover_stale_lock(lock_path: Path, *, force: bool = False) -> bool:
        """Safely remove a lock ONLY if its owning PID is no longer alive (or force=True)."""
        existing = inspect_lock(lock_path)
        if existing is None:
            return False
        if existing.is_pid_alive() and not force:
            raise ResourceLockedError(
                f"Refusing to delete active lock held by running PID {existing.pid} at {lock_path}."
            )
        lock_path.unlink(missing_ok=True)
        return True

    def __enter__(self) -> ResourceLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.release()
