"""Contracts and exceptions for the SQLite WAL levitation checkpoint ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass


class OptimisticLockConflict(RuntimeError):
    """Raised when a commit's expected control version does not match the active tip."""


class IdempotencyDigestMismatch(ValueError):
    """Raised when an existing batch_key is replayed with a divergent payload digest."""


@dataclass(frozen=True)
class CheckpointRecord:
    """Committed or rolled-back control checkpoint stored in levitation_versions."""

    version: int
    batch_key: str
    parent_version: int
    weights: tuple[float, float, float, float]
    bias: float
    total_thrust_n: float
    active_count: int
    status: str
    digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class SegmentBatchRecord:
    """Per-sector telemetry commit record stored in segment_batches."""

    batch_key: str
    version: int
    sector_id: str
    reading_count: int
    exact_thrust_ratio: str
    retracted: bool
    payload_json: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data.pop("payload_json", None)
        return data


@dataclass(frozen=True)
class EddyHoldRecord:
    """Audit record for quarantined or attenuated eddy-current sectors."""

    hold_id: int
    version: int
    sector_id: str
    action: str
    anomaly_score: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CommitResult:
    """Outcome of a transactional checkpoint commit or idempotent replay."""

    accepted: bool
    idempotent_replay: bool
    version: int
    batch_key: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StepAuditRecord:
    """Durable per-version audit snapshot persisted alongside a checkpoint."""

    version: int
    batch_key: str
    parent_version: int
    applied_samples: int
    accumulated_samples: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    clip_ratio: float
    calibration_amplitude: float
    effective_lr: float
    mean_sq_error: float
    cumulative_clipped_steps: int
    distinct_reading_count: int
    audit_digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SliceAuditRecord:
    """Durable per-version telemetry slicing / truncation diagnostics."""

    version: int
    batch_key: str
    input_count: int
    active_count: int
    dropped_future: int
    dropped_stale_window: int
    dropped_padding: int
    dropped_coasting: int
    dropped_invalid: int
    dropped_duplicate_id: int
    dropped_revoked_epoch: int
    dropped_future_epoch: int
    dropped_stale_epoch: int
    accepted_late_backfill: int
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SampleAuditTotals:
    """Cumulative sample / truncation audit projected from durable ledgers."""

    versions_committed: int
    versions_rolled_back: int
    total_applied_samples: int
    total_samples_across_commits: int
    total_clipped_steps: int
    total_calibration_amplitude: float
    last_accumulated_samples: int
    distinct_reading_count: int
    duplicate_sample_slots: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["total_calibration_amplitude"] = round(self.total_calibration_amplitude, 12)
        return data


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of rolling back the checkpoint tip to a prior committed version."""

    rolled_back_from: int
    restored_version: int
    invalidated_versions: tuple[int, ...]
    restored_weights: tuple[float, float, float, float]
    restored_bias: float
    restored_active_count: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["invalidated_versions"] = list(self.invalidated_versions)
        data["restored_weights"] = list(self.restored_weights)
        return data
