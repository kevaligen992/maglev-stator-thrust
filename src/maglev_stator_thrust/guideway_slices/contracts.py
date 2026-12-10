"""Data contracts for long-stator guideway telemetry slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StatorReading:
    """Single substation telemetry observation along a long-stator sector."""

    reading_id: str
    sector_id: str
    substation_id: str
    event_ts_ms: int
    airgap_mm: float
    id_current_a: float
    iq_current_a: float
    stator_temp_c: float
    speed_mps: float
    measured_thrust_n: float
    coasting_flag: bool = False
    is_padding: bool = False
    sensor_valid: bool = True
    control_epoch: int = 1

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.sector_id, self.substation_id, self.event_ts_ms, self.reading_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StatorReading:
        return cls(
            reading_id=str(payload["reading_id"]),
            sector_id=str(payload["sector_id"]),
            substation_id=str(payload["substation_id"]),
            event_ts_ms=int(payload["event_ts_ms"]),
            airgap_mm=float(payload["airgap_mm"]),
            id_current_a=float(payload["id_current_a"]),
            iq_current_a=float(payload["iq_current_a"]),
            stator_temp_c=float(payload["stator_temp_c"]),
            speed_mps=float(payload["speed_mps"]),
            measured_thrust_n=float(payload["measured_thrust_n"]),
            coasting_flag=bool(payload.get("coasting_flag", False)),
            is_padding=bool(payload.get("is_padding", False)),
            sensor_valid=bool(payload.get("sensor_valid", True)),
            control_epoch=int(payload.get("control_epoch", 1)),
        )


@dataclass(frozen=True)
class SlicePolicy:
    """Causal headway window, control-epoch arbitration, and physical mask rules.

    ``active_control_epoch`` enables control-version adjudication for incoming
    telemetry frames. ``expected_control_epoch`` is an accepted alias used when
    the active epoch is not supplied explicitly. Frames from a revoked epoch are
    always rejected; frames from an older (stale) epoch are admitted only when
    their event timestamp falls inside ``late_backfill_grace_ms`` of the cutoff,
    which lets genuinely late backfill through without reopening expired
    control versions indefinitely. Frames from a future epoch are rejected.
    Leaving both epoch fields as ``None`` disables epoch adjudication.
    """

    cutoff_ts_ms: int
    window_span_ms: int = 60_000
    min_airgap_mm: float = 2.0
    max_airgap_mm: float = 25.0
    max_abs_current_a: float = 2_500.0
    min_temp_c: float = -40.0
    max_temp_c: float = 220.0
    exclude_coasting: bool = True
    active_control_epoch: int | None = None
    expected_control_epoch: int | None = None
    late_backfill_grace_ms: int = 0
    revoked_control_epochs: tuple[int, ...] = ()

    def resolved_control_epoch(self) -> int | None:
        """Return the active control epoch to enforce, honouring the alias field."""
        if self.active_control_epoch is not None:
            return self.active_control_epoch
        return self.expected_control_epoch

    def revoked_epoch_set(self) -> frozenset[int]:
        return frozenset(self.revoked_control_epochs)


@dataclass(frozen=True)
class SliceDiagnostics:
    """Summary counters for dropped and retained telemetry slots."""

    input_count: int
    active_count: int
    dropped_future: int
    dropped_stale_window: int
    dropped_padding: int
    dropped_coasting: int
    dropped_invalid: int
    dropped_duplicate_id: int
    dropped_revoked_epoch: int = 0
    dropped_future_epoch: int = 0
    dropped_stale_epoch: int = 0
    accepted_late_backfill: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class SlicedSegment:
    """Canonicalized active telemetry slice for a single guideway sector."""

    sector_id: str
    cutoff_ts_ms: int
    active_readings: tuple[StatorReading, ...]
    diagnostics: SliceDiagnostics
    canonical_digest: str


@dataclass(frozen=True)
class SegmentPartitionPlan:
    """Deterministic partition layout over active readings for replay."""

    mode: str
    batch_size: int
    partitions: tuple[tuple[StatorReading, ...], ...]
