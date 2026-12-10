"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic concurrency."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Sequence

from ..eddy_drift_fence.contracts import SectorDriftDecision
from ..stator_seg_reduce.contracts import ReducedSectorThrust
from ..thrust_step_acc.contracts import ThrustModelState
from .contracts import (
    CheckpointRecord,
    CommitResult,
    EddyHoldRecord,
    IdempotencyDigestMismatch,
    OptimisticLockConflict,
    RollbackResult,
    SampleAuditTotals,
    SegmentBatchRecord,
    SliceAuditRecord,
    StepAuditRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS levitation_versions ("
    "version INTEGER PRIMARY KEY, batch_key TEXT NOT NULL UNIQUE, parent_version INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, total_thrust_n REAL NOT NULL, "
    "active_count INTEGER NOT NULL, status TEXT NOT NULL, digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS segment_batches ("
    "batch_key TEXT NOT NULL, sector_id TEXT NOT NULL, version INTEGER NOT NULL, "
    "reading_count INTEGER NOT NULL, exact_thrust_ratio TEXT NOT NULL, "
    "retracted INTEGER NOT NULL DEFAULT 0, payload_json TEXT NOT NULL, PRIMARY KEY (batch_key, sector_id));"
    "CREATE TABLE IF NOT EXISTS eddy_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, version INTEGER NOT NULL, sector_id TEXT NOT NULL, "
    "action TEXT NOT NULL, anomaly_score REAL NOT NULL, reason TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS step_audits ("
    "version INTEGER PRIMARY KEY, batch_key TEXT NOT NULL, parent_version INTEGER NOT NULL, "
    "applied_samples INTEGER NOT NULL, accumulated_samples INTEGER NOT NULL, "
    "raw_grad_norm REAL NOT NULL, clipped_grad_norm REAL NOT NULL, was_clipped INTEGER NOT NULL, "
    "clip_ratio REAL NOT NULL, calibration_amplitude REAL NOT NULL, effective_lr REAL NOT NULL, "
    "mean_sq_error REAL NOT NULL, cumulative_clipped_steps INTEGER NOT NULL, "
    "distinct_reading_count INTEGER NOT NULL DEFAULT 0, audit_digest TEXT NOT NULL DEFAULT '', "
    "created_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS slice_audits ("
    "version INTEGER PRIMARY KEY, batch_key TEXT NOT NULL, input_count INTEGER NOT NULL, "
    "active_count INTEGER NOT NULL, dropped_future INTEGER NOT NULL, dropped_stale_window INTEGER NOT NULL, "
    "dropped_padding INTEGER NOT NULL, dropped_coasting INTEGER NOT NULL, dropped_invalid INTEGER NOT NULL, "
    "dropped_duplicate_id INTEGER NOT NULL, dropped_revoked_epoch INTEGER NOT NULL DEFAULT 0, "
    "dropped_future_epoch INTEGER NOT NULL DEFAULT 0, dropped_stale_epoch INTEGER NOT NULL DEFAULT 0, "
    "accepted_late_backfill INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL);"
)


def _step_audit_to_record(row: sqlite3.Row) -> "StepAuditRecord":
    return StepAuditRecord(
        version=int(row["version"]),
        batch_key=str(row["batch_key"]),
        parent_version=int(row["parent_version"]),
        applied_samples=int(row["applied_samples"]),
        accumulated_samples=int(row["accumulated_samples"]),
        raw_grad_norm=float(row["raw_grad_norm"]),
        clipped_grad_norm=float(row["clipped_grad_norm"]),
        was_clipped=bool(row["was_clipped"]),
        clip_ratio=float(row["clip_ratio"]),
        calibration_amplitude=float(row["calibration_amplitude"]),
        effective_lr=float(row["effective_lr"]),
        mean_sq_error=float(row["mean_sq_error"]),
        cumulative_clipped_steps=int(row["cumulative_clipped_steps"]),
        distinct_reading_count=int(row["distinct_reading_count"]),
        audit_digest=str(row["audit_digest"]),
        created_at_ms=int(row["created_at_ms"]),
    )


def _slice_audit_to_record(row: sqlite3.Row) -> "SliceAuditRecord":
    return SliceAuditRecord(
        version=int(row["version"]),
        batch_key=str(row["batch_key"]),
        input_count=int(row["input_count"]),
        active_count=int(row["active_count"]),
        dropped_future=int(row["dropped_future"]),
        dropped_stale_window=int(row["dropped_stale_window"]),
        dropped_padding=int(row["dropped_padding"]),
        dropped_coasting=int(row["dropped_coasting"]),
        dropped_invalid=int(row["dropped_invalid"]),
        dropped_duplicate_id=int(row["dropped_duplicate_id"]),
        dropped_revoked_epoch=int(row["dropped_revoked_epoch"]),
        dropped_future_epoch=int(row["dropped_future_epoch"]),
        dropped_stale_epoch=int(row["dropped_stale_epoch"]),
        accepted_late_backfill=int(row["accepted_late_backfill"]),
        created_at_ms=int(row["created_at_ms"]),
    )


class LevitationCheckpointStore:
    """Durable SQLite WAL ledger for stator checkpoints, segments, and eddy holds."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_weights: tuple[float, float, float, float] = (0.15, 0.35, 0.95, -0.10),
        initial_bias: float = 48.0,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=3000;")
        self._conn.executescript(SCHEMA_SQL)
        self._seed_genesis(initial_weights, initial_bias)

    def _seed_genesis(self, weights: tuple[float, float, float, float], bias: float) -> None:
        with self._lock:
            if self._conn.execute("SELECT 1 FROM levitation_versions WHERE version = 1").fetchone() is None:
                self._conn.execute(
                    "INSERT INTO levitation_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (1, "genesis_epoch_01", 0, json.dumps(list(weights)), float(bias), 0.0, 0, "committed", "genesis", int(time.time() * 1000)),
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointRecord:
        w = json.loads(row["weights_json"])
        return CheckpointRecord(
            int(row["version"]), str(row["batch_key"]), int(row["parent_version"]),
            (float(w[0]), float(w[1]), float(w[2]), float(w[3])), float(row["bias"]),
            float(row["total_thrust_n"]), int(row["active_count"]),
            str(row["status"]), str(row["digest"]), int(row["created_at_ms"]),
        )

    def get_active_checkpoint(self) -> CheckpointRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM levitation_versions WHERE status = 'committed' ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("levitation_versions has no committed checkpoint")
            return self._row_to_checkpoint(row)

    def get_checkpoint(self, version: int) -> CheckpointRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM levitation_versions WHERE version = ?", (version,)).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self) -> tuple[CheckpointRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM levitation_versions ORDER BY version ASC").fetchall()
            return tuple(self._row_to_checkpoint(r) for r in rows)

    def list_segment_batches(self, include_retracted: bool = True) -> tuple[SegmentBatchRecord, ...]:
        with self._lock:
            sql = "SELECT * FROM segment_batches ORDER BY version ASC, sector_id ASC" if include_retracted else (
                "SELECT * FROM segment_batches WHERE retracted = 0 ORDER BY version ASC, sector_id ASC"
            )
            rows = self._conn.execute(sql).fetchall()
            return tuple(
                SegmentBatchRecord(
                    str(r["batch_key"]), int(r["version"]), str(r["sector_id"]),
                    int(r["reading_count"]), str(r["exact_thrust_ratio"]),
                    bool(r["retracted"]), str(r["payload_json"]),
                )
                for r in rows
            )

    def list_eddy_holds(self) -> tuple[EddyHoldRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM eddy_holds ORDER BY hold_id ASC").fetchall()
            return tuple(
                EddyHoldRecord(int(r["hold_id"]), int(r["version"]), str(r["sector_id"]), str(r["action"]), float(r["anomaly_score"]), str(r["reason"]))
                for r in rows
            )

    def get_rolled_back_versions(self) -> tuple[int, ...]:
        """Return every version durably marked rolled back, ascending."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT version FROM levitation_versions WHERE status = 'rolled_back' ORDER BY version ASC"
            ).fetchall()
            return tuple(int(r["version"]) for r in rows)

    def list_step_audits(self) -> tuple[StepAuditRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM step_audits ORDER BY version ASC").fetchall()
            return tuple(_step_audit_to_record(r) for r in rows)

    def get_step_audit(self, version: int) -> StepAuditRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM step_audits WHERE version = ?", (version,)).fetchone()
            return _step_audit_to_record(row) if row is not None else None

    def list_slice_audits(self) -> tuple[SliceAuditRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM slice_audits ORDER BY version ASC").fetchall()
            return tuple(_slice_audit_to_record(r) for r in rows)

    def get_slice_audit(self, version: int) -> SliceAuditRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM slice_audits WHERE version = ?", (version,)).fetchone()
            return _slice_audit_to_record(row) if row is not None else None

    def get_latest_committed_step_audit(self) -> StepAuditRecord | None:
        """Return the step audit for the active committed tip, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT sa.* FROM step_audits sa JOIN levitation_versions lv ON lv.version = sa.version "
                "WHERE lv.status = 'committed' ORDER BY sa.version DESC LIMIT 1"
            ).fetchone()
            return _step_audit_to_record(row) if row is not None else None

    def sample_audit_totals(self) -> SampleAuditTotals:
        """Aggregate durable sample and truncation audit across all versions.

        Counts only committed versions for calibration / clipping totals while
        reporting how many versions were rolled back. ``distinct_reading_count``
        is the number of non-retracted segment rows, so it is auditable against
        accumulated samples even across restarts.
        """
        with self._lock:
            version_row = self._conn.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN status = 'committed' THEN 1 ELSE 0 END), 0) AS committed, "
                "COALESCE(SUM(CASE WHEN status = 'rolled_back' THEN 1 ELSE 0 END), 0) AS rolled_back "
                "FROM levitation_versions"
            ).fetchone()
            step_row = self._conn.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN lv.status = 'committed' THEN sa.applied_samples ELSE 0 END), 0) AS applied, "
                "COALESCE(SUM(CASE WHEN lv.status = 'committed' THEN sa.accumulated_samples ELSE 0 END), 0) AS samples_all, "
                "COALESCE(SUM(CASE WHEN lv.status = 'committed' THEN sa.cumulative_clipped_steps ELSE 0 END), 0) AS clipped, "
                "COALESCE(SUM(CASE WHEN lv.status = 'committed' THEN sa.calibration_amplitude ELSE 0.0 END), 0.0) AS amplitude "
                "FROM step_audits sa JOIN levitation_versions lv ON lv.version = sa.version"
            ).fetchone()
            seg_row = self._conn.execute(
                "SELECT COUNT(DISTINCT json_extract(j.value, '$.reading_id')) AS distinct_ids, "
                "(SELECT COALESCE(SUM(json_array_length(payload_json)), 0) "
                "FROM segment_batches WHERE retracted = 0) AS total_slots "
                "FROM segment_batches sb, json_each(sb.payload_json) j WHERE sb.retracted = 0"
            ).fetchone()
            last_row = self._conn.execute(
                "SELECT sa.accumulated_samples FROM step_audits sa JOIN levitation_versions lv "
                "ON lv.version = sa.version WHERE lv.status = 'committed' "
                "ORDER BY sa.version DESC LIMIT 1"
            ).fetchone()
            distinct = int(seg_row["distinct_ids"] or 0) if seg_row is not None else 0
            total_slots = int(seg_row["total_slots"] or 0) if seg_row is not None else 0
            return SampleAuditTotals(
                versions_committed=int(version_row["committed"]),
                versions_rolled_back=int(version_row["rolled_back"]),
                total_applied_samples=int(step_row["applied"]),
                total_samples_across_commits=int(step_row["samples_all"]),
                total_clipped_steps=int(step_row["clipped"]),
                total_calibration_amplitude=float(step_row["amplitude"] or 0.0),
                last_accumulated_samples=int(last_row["accumulated_samples"]) if last_row is not None else 0,
                distinct_reading_count=distinct,
                duplicate_sample_slots=max(0, total_slots - distinct),
            )

    def commit_checkpoint(
        self,
        batch_key: str,
        expected_version: int,
        digest: str,
        model_state: ThrustModelState,
        reduced_sectors: Sequence[ReducedSectorThrust],
        sector_payloads: dict[str, str],
        drift_decisions: Sequence[SectorDriftDecision],
        step_audit: StepAuditRecord | None = None,
        slice_audit: SliceAuditRecord | None = None,
    ) -> CommitResult:
        """Atomically commit a new version using BEGIN IMMEDIATE optimistic concurrency.

        ``step_audit`` and ``slice_audit`` are persisted inside the same
        transaction as the checkpoint so calibration amplitude, clipping
        statistics, and sample / truncation audits survive restarts.
        """
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM levitation_versions WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    self._conn.execute("ROLLBACK")
                    if str(existing["digest"]) != digest:
                        raise IdempotencyDigestMismatch(f"batch_key={batch_key} already exists with different digest")
                    return CommitResult(True, True, int(existing["version"]), batch_key, "idempotent replay matched existing checkpoint")

                tip = self._conn.execute(
                    "SELECT version FROM levitation_versions WHERE status = 'committed' ORDER BY version DESC LIMIT 1"
                ).fetchone()
                active_ver = int(tip["version"]) if tip is not None else 0
                if expected_version != active_ver:
                    self._conn.execute("ROLLBACK")
                    raise OptimisticLockConflict(f"expected_version={expected_version} conflicts with active={active_ver}")

                max_row = self._conn.execute("SELECT COALESCE(MAX(version), 0) AS m FROM levitation_versions").fetchone()
                next_ver = int(max_row["m"]) + 1
                total_thrust = sum(sec.total_thrust_n for sec in reduced_sectors)
                active_count = sum(sec.active_count for sec in reduced_sectors)
                now_ms = int(time.time() * 1000)

                self._conn.execute(
                    "INSERT INTO levitation_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        next_ver, batch_key, active_ver, json.dumps(list(model_state.weights)),
                        float(model_state.bias), float(total_thrust), int(active_count),
                        "committed", digest, now_ms,
                    ),
                )
                for sec in reduced_sectors:
                    self._conn.execute(
                        "INSERT INTO segment_batches VALUES (?, ?, ?, ?, ?, 0, ?)",
                        (batch_key, sec.sector_id, next_ver, sec.active_count, sec.exact_thrust_ratio, sector_payloads.get(sec.sector_id, "[]")),
                    )
                for dec in drift_decisions:
                    if dec.action in {"quarantine", "attenuate"}:
                        self._conn.execute(
                            "INSERT INTO eddy_holds (version, sector_id, action, anomaly_score, reason) VALUES (?, ?, ?, ?, ?)",
                            (next_ver, dec.sector_id, dec.action, float(dec.anomaly_score), dec.reason),
                        )
                if step_audit is not None:
                    self._conn.execute(
                        "INSERT INTO step_audits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            next_ver, batch_key, int(step_audit.parent_version), int(step_audit.applied_samples),
                            int(step_audit.accumulated_samples), float(step_audit.raw_grad_norm),
                            float(step_audit.clipped_grad_norm), 1 if step_audit.was_clipped else 0,
                            float(step_audit.clip_ratio), float(step_audit.calibration_amplitude),
                            float(step_audit.effective_lr), float(step_audit.mean_sq_error),
                            int(step_audit.cumulative_clipped_steps), int(step_audit.distinct_reading_count),
                            str(step_audit.audit_digest), now_ms,
                        ),
                    )
                if slice_audit is not None:
                    self._conn.execute(
                        "INSERT INTO slice_audits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            next_ver, batch_key, int(slice_audit.input_count), int(slice_audit.active_count),
                            int(slice_audit.dropped_future), int(slice_audit.dropped_stale_window),
                            int(slice_audit.dropped_padding), int(slice_audit.dropped_coasting),
                            int(slice_audit.dropped_invalid), int(slice_audit.dropped_duplicate_id),
                            int(slice_audit.dropped_revoked_epoch), int(slice_audit.dropped_future_epoch),
                            int(slice_audit.dropped_stale_epoch), int(slice_audit.accepted_late_backfill),
                            now_ms,
                        ),
                    )
                self._conn.execute("COMMIT")
                return CommitResult(True, False, next_ver, batch_key, f"committed version {next_ver}")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def mark_segment_retracted(self, batch_key: str, sector_id: str) -> SegmentBatchRecord:
        """Flag a previously committed sector batch as retracted inside BEGIN IMMEDIATE."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM segment_batches WHERE batch_key = ? AND sector_id = ?", (batch_key, sector_id)
                ).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK")
                    raise KeyError(f"segment batch not found: {batch_key}/{sector_id}")
                self._conn.execute(
                    "UPDATE segment_batches SET retracted = 1 WHERE batch_key = ? AND sector_id = ?",
                    (batch_key, sector_id),
                )
                self._conn.execute("COMMIT")
                return SegmentBatchRecord(
                    str(row["batch_key"]), int(row["version"]), str(row["sector_id"]),
                    int(row["reading_count"]), str(row["exact_thrust_ratio"]), True, str(row["payload_json"]),
                )
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int) -> RollbackResult:
        """Roll back committed versions newer than target_version and isolate stale tips."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute(
                    "SELECT * FROM levitation_versions WHERE version = ? AND status = 'committed'", (target_version,)
                ).fetchone()
                if target_row is None:
                    self._conn.execute("ROLLBACK")
                    raise ValueError(f"target_version={target_version} is not an active committed version")

                tip_row = self._conn.execute(
                    "SELECT version FROM levitation_versions WHERE status = 'committed' ORDER BY version DESC LIMIT 1"
                ).fetchone()
                current_tip = int(tip_row["version"])
                if target_version > current_tip:
                    self._conn.execute("ROLLBACK")
                    raise ValueError(f"target_version={target_version} exceeds active tip {current_tip}")

                inv_rows = self._conn.execute(
                    "SELECT version FROM levitation_versions WHERE version > ? AND status = 'committed' ORDER BY version ASC",
                    (target_version,),
                ).fetchall()
                invalidated = tuple(int(r["version"]) for r in inv_rows)
                if invalidated:
                    self._conn.execute(
                        "UPDATE levitation_versions SET status = 'rolled_back' WHERE version > ? AND status = 'committed'",
                        (target_version,),
                    )
                    self._conn.execute("UPDATE segment_batches SET retracted = 1 WHERE version > ?", (target_version,))

                self._conn.execute("COMMIT")
                ckpt = self._row_to_checkpoint(target_row)
                return RollbackResult(current_tip, ckpt.version, invalidated, ckpt.weights, ckpt.bias, ckpt.active_count)
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
