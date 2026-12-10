# Data & API Specification: Maglev Stator Thrust Service

## 1. Telemetry Reading Schema (`StatorReading`)

| Field | Type | Constraints / Semantics |
| --- | --- | --- |
| `reading_id` | `str` | Unique telemetry slot identifier (deduplicated per slice) |
| `sector_id` | `str` | Guideway stator sector identifier (e.g., `SEC-EAST-01`) |
| `substation_id` | `str` | Wayside traction substation identifier (e.g., `SUB-E01`) |
| `event_ts_ms` | `int` | Event timestamp in epoch milliseconds; must satisfy `<= cutoff_ts_ms` |
| `airgap_mm` | `float` | Levitation airgap in millimeters; physical bounds `[2.0, 25.0]` |
| `id_current_a` | `float` | Direct-axis stator phase current in amperes; `abs <= 2500.0` |
| `iq_current_a` | `float` | Quadrature-axis thrust current in amperes; `abs <= 2500.0` |
| `stator_temp_c` | `float` | Stator winding temperature in Celsius; bounds `[-40.0, 220.0]` |
| `speed_mps` | `float` | Vehicle speed in meters per second; bounds `[-5.0, 250.0]` |
| `measured_thrust_n` | `float` | Measured longitudinal electromagnetic thrust in newtons; `abs <= 500000.0` |
| `coasting_flag` | `bool` | Excluded when `SlicePolicy.exclude_coasting` is enabled |
| `is_padding` | `bool` | Padding slot; excluded with strictly zero contribution |
| `sensor_valid` | `bool` | Sensor health bit; `false` excludes slot |
| `control_epoch` | `int` | Source control epoch metadata |

## 2. SQLite WAL Persistence Schema

- `levitation_versions`:
  - `version INTEGER PRIMARY KEY`
  - `batch_key TEXT NOT NULL UNIQUE`
  - `parent_version INTEGER NOT NULL`
  - `weights_json TEXT NOT NULL` (4-element float array)
  - `bias REAL NOT NULL`
  - `total_thrust_n REAL NOT NULL`
  - `active_count INTEGER NOT NULL`
  - `status TEXT NOT NULL` (`committed` or `rolled_back`)
  - `digest TEXT NOT NULL` (SHA-256 canonical slice digest)
  - `created_at_ms INTEGER NOT NULL`
- `segment_batches`:
  - Composite primary key `(batch_key, sector_id)`
  - Stores `version`, `reading_count`, `exact_thrust_ratio`, `retracted` (`0`/`1`), and canonical `payload_json`.
- `eddy_holds`:
  - `hold_id INTEGER PRIMARY KEY AUTOINCREMENT`
  - Records `version`, `sector_id`, `action` (`quarantine` or `attenuate`), `anomaly_score`, and `reason`.
- `step_audits` (durable calibration audit, one row per committed version):
  - `version INTEGER PRIMARY KEY`, `batch_key`, `parent_version`
  - `applied_samples`, `accumulated_samples`, `cumulative_clipped_steps`
  - `raw_grad_norm`, `clipped_grad_norm`, `was_clipped`, `clip_ratio`
  - `calibration_amplitude` (true L2 norm of the applied parameter delta)
  - `effective_lr`, `mean_sq_error`, `distinct_reading_count`, `audit_digest`, `created_at_ms`
- `slice_audits` (durable truncation audit, one row per committed version):
  - `version INTEGER PRIMARY KEY`, `batch_key`, `input_count`, `active_count`
  - `dropped_future`, `dropped_stale_window`, `dropped_padding`, `dropped_coasting`, `dropped_invalid`, `dropped_duplicate_id`
  - `dropped_revoked_epoch`, `dropped_future_epoch`, `dropped_stale_epoch`, `accepted_late_backfill`
  - `created_at_ms`

Audit rows are written inside the same `BEGIN IMMEDIATE` transaction as the version and segment rows, so calibration amplitude, clipping statistics, and cumulative sample counters survive process restarts and are never observably out of sync with the checkpoint tip.

### Control-Epoch Adjudication

Incoming readings carry a `control_epoch`. When a pipeline is constructed with an active `control_epoch`, the slicer adjudicates each frame:

| Condition | Verdict |
| --- | --- |
| epoch in `revoked_control_epochs` | `revoked_epoch` (always rejected) |
| epoch == active epoch | `active` |
| epoch > active epoch | `future_epoch` (rejected) |
| epoch < active epoch and event within `late_backfill_grace_ms` of cutoff | `late_backfill` (accepted) |
| epoch < active epoch otherwise | `stale_epoch` (rejected) |

Revoked epochs are rebuilt from durable `levitation_versions.status = 'rolled_back'` rows on startup, so rollback fencing follows version switches across restarts.


## 3. HTTP Endpoints

### `GET /healthz`
Returns `200 OK`:
```json
{"status": "ok", "service": "maglev-stator-thrust", "active_version": 1}
```

### `GET /routes`
Returns `200 OK` with the full list of supported HTTP routes and methods.

### `POST /api/v1/stator/commit`
Request JSON:
```json
{
  "batch_key": "east_corridor_cycle_01",
  "expected_version": 1,
  "cutoff_ts_ms": 1733740860000,
  "window_span_ms": 60000,
  "batch_size": 4,
  "control_epoch": 2,
  "late_backfill_grace_ms": 5000,
  "readings": []
}
```
`control_epoch` and `late_backfill_grace_ms` are optional per-request overrides of the pipeline's epoch policy; omitting them uses the server defaults.
Responses:
- `201 Created`: New checkpoint committed.
- `200 OK`: Idempotent replay with matching `batch_key` and canonical digest.
- `400 Bad Request`: Missing required fields or malformed JSON.
- `409 Conflict`: Optimistic version mismatch, revoked control version, or divergent digest for an existing `batch_key`.

### `GET /api/v1/stator/versions`
Returns `200 OK` with `active_version`, `model_state`, `global_thrust`, `revoked_versions`, `checkpoints`, `segment_batches`, `eddy_holds`, `step_audits`, `slice_audits`, and a cumulative `sample_audit` summary (`versions_committed`, `versions_rolled_back`, `total_applied_samples`, `total_samples_across_commits`, `total_clipped_steps`, `total_calibration_amplitude`, `last_accumulated_samples`, `distinct_reading_count`, `duplicate_sample_slots`).

### `POST /api/v1/stator/retract`
Request JSON: `{"batch_key": "...", "sector_id": "..."}`
Responses: `200 OK` with exact `retracted_ids`, `removed_count`, `thrust_delta_n`, and rebuilt `remaining_global_thrust`; `404 Not Found` if segment does not exist.

### `POST /api/v1/stator/rollback`
Request JSON: `{"target_version": 1}`
Responses: `200 OK` with `rollback`, `active_version`, `revoked_versions`, restored `model_state`, and rebuilt `global_thrust`; `400 Bad Request` if `target_version` is invalid.

## 4. CLI Contract (`python3 -m maglev_stator_thrust.cli`)

- `demo`: Commits east/west sample payloads, verifies idempotent replay, and prints structured JSON diagnostics.
- `bench --items N --batches B`: Emits `items`, `batches`, `total_elapsed_ms`, `throughput_items_per_sec`, `p95_ms`, and `peak_memory_kb`.
- `fault-replay --items N`: Emits six-topology parity results, stale-version/retraction/rollback fault checks, durable-audit restart checks (`persisted_audit`, `sample_counters_restored`, epoch adjudication), and linear memory scaling probe JSON.
- `serve --host H --port P --db PATH`: Serves the JSON HTTP API using `ThreadingHTTPServer`.

## 5. Phase-2 Schema Extensions

1. Add optional `corridor_id` partitioning to `levitation_versions` and `segment_batches` for multi-line deployments.
2. Add optional `retraction_reason` audit metadata to `POST /api/v1/stator/retract`.
