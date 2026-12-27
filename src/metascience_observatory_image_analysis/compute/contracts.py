"""Backend identities and admission contracts shared by every consumer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict


class BackendUnavailable(RuntimeError):
    """Required execution could not complete; never a scientific negative."""


class ExecutionCancelled(BackendUnavailable):
    """An interrupted run must not start a fallback workload."""


class QueueFull(BackendUnavailable):
    """Back-pressure, not failure: the device's request queue is full. The
    client waits it out, then falls back by name; never an unavailable mask."""


class WorkerCodeMismatch(BackendUnavailable):
    """The broker's worker runs localization code other than the client's.
    Its masks would be filed under the client's signature, so it refuses."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Execution:
    requested: str
    device: str
    workload: str
    reason: str
    runtime: dict
    qualified: bool = False

    def identity(self):
        # Why it was selected is telemetry, not numerical behavior.
        from .devices import workload_signature

        return {
            "device": self.device,
            "workload": self.workload,
            "precision": "float32",
            "tf32": False,
            "runtime": self.runtime,
            "implementation": workload_signature(self.workload),
        }

    def record(self):
        return asdict(self)


@dataclass(frozen=True)
class DeviceBudget:
    total_bytes: int
    ceiling_bytes: int
    reserve_bytes: int

    @classmethod
    def resolve(cls, total, free, ceiling=None, reserve=None):
        if (
            total < 0
            or free < 0
            or ceiling is not None
            and ceiling <= 0
            or reserve is not None
            and reserve < 0
        ):
            raise ValueError("Invalid accelerator memory budget")
        margin = max(1024**3, int(0.1 * total)) if reserve is None else reserve
        limit = int(0.8 * total) if ceiling is None else ceiling
        return cls(total, max(0, min(limit, free - margin)), margin)

    def permits(self, resident, reserved, incremental, free):
        return (
            min(resident, reserved, incremental, free) >= 0
            and resident + reserved + incremental <= self.ceiling_bytes
            and incremental <= max(0, free - self.reserve_bytes)
        )
