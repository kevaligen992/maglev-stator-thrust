"""Exact rational micro-newton stator segment reducer with late retraction.

Per-reading contributions are quantized once onto fixed integer grids (weight
on ``WEIGHT_SCALE``, weighted thrust on micro-newtons, flux energy on
nano-joules).  The accumulator therefore holds plain integers with fixed
denominators, which keeps both latency and peak memory linear in the number of
readings instead of letting rational denominators grow multiplicatively.  The
per-item quantization is deterministic, so single-item, micro-slice, full,
shuffled, multi-sector, and padded executions still produce bit-identical
``exact_thrust_ratio`` / ``exact_weighted_ratio`` values, and late retraction
remains exact integer subtraction.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import math
from typing import Iterable, Sequence

from ..guideway_slices.contracts import SlicedSegment, StatorReading
from .contracts import ReducedSectorThrust, RetractionDelta, SegmentAccumulator

MICRO_SCALE = 1_000_000
MILLI_SCALE = 1_000
WEIGHT_SCALE = 1_000_000_000
ENERGY_SCALE = 1_000_000_000
NOMINAL_AIRGAP_MM = 10.0


def _round_fraction_to_int(value: Fraction, scale: int) -> int:
    """Round ``value * scale`` to the nearest integer, half away from zero."""
    numerator = value.numerator * scale
    denominator = value.denominator
    if numerator >= 0:
        return (2 * numerator + denominator) // (2 * denominator)
    return -((-2 * numerator + denominator) // (2 * denominator))


class ExactSegmentReducer:
    """Micro-newton quantized exact reducer invariant to batching and permutation."""

    def __init__(self, micro_scale: int = MICRO_SCALE) -> None:
        if micro_scale <= 0:
            raise ValueError("micro_scale must be positive")
        self._scale = micro_scale

    @property
    def micro_scale(self) -> int:
        return self._scale

    @property
    def weight_scale(self) -> int:
        return WEIGHT_SCALE

    @property
    def energy_scale(self) -> int:
        return ENERGY_SCALE

    def quantize_to_int(self, value: float) -> int:
        """Quantize a finite float onto the exact micro-unit integer grid."""
        if not math.isfinite(value):
            raise ValueError(f"non-finite numeric value: {value}")
        return int(round(value * self._scale))

    def quantize_fraction(self, value: float) -> Fraction:
        return Fraction(self.quantize_to_int(value), self._scale)

    def empty_accumulator(self, sector_id: str = "ALL") -> SegmentAccumulator:
        return SegmentAccumulator(
            sector_id=sector_id,
            active_count=0,
            thrust_sum_un=0,
            weighted_thrust_num=0,
            weighted_thrust_den=self._scale,
            weight_sum_num=0,
            weight_sum_den=WEIGHT_SCALE,
            airgap_sum_um=0,
            speed_sum_um=0,
            flux_energy_num=0,
            flux_energy_den=ENERGY_SCALE,
            peak_temp_mc=-1_000_000,
            reading_ids=frozenset(),
        )

    def _is_eligible(self, r: StatorReading) -> bool:
        if r.is_padding or r.coasting_flag or not r.sensor_valid:
            return False
        vals = (r.airgap_mm, r.id_current_a, r.iq_current_a, r.stator_temp_c, r.speed_mps, r.measured_thrust_n)
        return all(math.isfinite(v) for v in vals)

    def _propulsion_weight_fraction(self, reading: StatorReading) -> Fraction:
        """Deterministic positive weight favoring nominal airgap and q-axis alignment."""
        gap_err = self.quantize_fraction(abs(reading.airgap_mm - NOMINAL_AIRGAP_MM))
        iq_q = self.quantize_fraction(abs(reading.iq_current_a))
        id_q = self.quantize_fraction(abs(reading.id_current_a))
        return ((iq_q + Fraction(1)) / (iq_q + id_q + Fraction(2))) / (Fraction(1) + gap_err)

    def _flux_energy_fraction(self, reading: StatorReading) -> Fraction:
        """Quantized electromagnetic airgap energy proxy (Joules per active pole)."""
        iq_q = self.quantize_fraction(reading.iq_current_a)
        id_q = self.quantize_fraction(reading.id_current_a)
        gap_m = self.quantize_fraction(reading.airgap_mm) / Fraction(1_000)
        return (iq_q * iq_q + id_q * id_q) * gap_m * Fraction(1, 2_000)

    def _weighted_thrust_units(self, thrust_un: int, weight_units: int) -> int:
        """Quantize ``thrust * weight`` onto the micro-newton grid with integer math."""
        if thrust_un >= 0:
            return (2 * thrust_un * weight_units + WEIGHT_SCALE) // (2 * WEIGHT_SCALE)
        return -((-2 * thrust_un * weight_units + WEIGHT_SCALE) // (2 * WEIGHT_SCALE))

    def reduce_single(self, reading: StatorReading, sector_id: str | None = None) -> SegmentAccumulator:
        """Convert one reading into a quantized exact SegmentAccumulator."""
        target = reading.sector_id if sector_id is None else sector_id
        if not self._is_eligible(reading):
            return self.empty_accumulator(target)

        thrust_un = self.quantize_to_int(reading.measured_thrust_n)
        weight_f = self._propulsion_weight_fraction(reading)
        weight_units = _round_fraction_to_int(weight_f, WEIGHT_SCALE)
        weighted_un = self._weighted_thrust_units(thrust_un, weight_units)
        energy_units = _round_fraction_to_int(self._flux_energy_fraction(reading), ENERGY_SCALE)
        return SegmentAccumulator(
            sector_id=target,
            active_count=1,
            thrust_sum_un=thrust_un,
            weighted_thrust_num=weighted_un,
            weighted_thrust_den=self._scale,
            weight_sum_num=weight_units,
            weight_sum_den=WEIGHT_SCALE,
            airgap_sum_um=self.quantize_to_int(reading.airgap_mm),
            speed_sum_um=self.quantize_to_int(reading.speed_mps),
            flux_energy_num=energy_units,
            flux_energy_den=ENERGY_SCALE,
            peak_temp_mc=int(round(reading.stator_temp_c * MILLI_SCALE)),
            reading_ids=frozenset({reading.reading_id}),
        )

    def merge_two(
        self,
        left: SegmentAccumulator,
        right: SegmentAccumulator,
        sector_id: str | None = None,
    ) -> SegmentAccumulator:
        """Associative and commutative exact merge of two disjoint accumulators."""
        resolved = sector_id or (left.sector_id if left.sector_id == right.sector_id else "ALL")
        if left.active_count == 0 and right.active_count == 0:
            return self.empty_accumulator(resolved)
        if left.active_count == 0:
            return replace(right, sector_id=resolved)
        if right.active_count == 0:
            return replace(left, sector_id=resolved)

        overlap = left.reading_ids & right.reading_ids
        if overlap:
            raise ValueError(f"duplicate reading_ids across merged accumulators: {sorted(overlap)[:3]}")

        return SegmentAccumulator(
            sector_id=resolved,
            active_count=left.active_count + right.active_count,
            thrust_sum_un=left.thrust_sum_un + right.thrust_sum_un,
            weighted_thrust_num=left.weighted_thrust_num + right.weighted_thrust_num,
            weighted_thrust_den=self._scale,
            weight_sum_num=left.weight_sum_num + right.weight_sum_num,
            weight_sum_den=WEIGHT_SCALE,
            airgap_sum_um=left.airgap_sum_um + right.airgap_sum_um,
            speed_sum_um=left.speed_sum_um + right.speed_sum_um,
            flux_energy_num=left.flux_energy_num + right.flux_energy_num,
            flux_energy_den=ENERGY_SCALE,
            peak_temp_mc=max(left.peak_temp_mc, right.peak_temp_mc),
            reading_ids=left.reading_ids | right.reading_ids,
        )

    def merge_many(self, accumulators: Iterable[SegmentAccumulator], sector_id: str = "ALL") -> SegmentAccumulator:
        """Reduce a sequence of partial accumulators into one exact accumulator."""
        result = self.empty_accumulator(sector_id)
        for item in accumulators:
            result = self.merge_two(result, item, sector_id=sector_id)
        return result

    def reduce_readings(self, readings: Sequence[StatorReading], sector_id: str = "ALL") -> SegmentAccumulator:
        """Exact reduction over readings (padding/coasting slots contribute zero).

        Built in a single linear pass so very large telemetry bursts do not pay
        repeated set-union copies on every element.
        """
        seen: set[str] = set()
        count = 0
        thrust_un = 0
        weighted_un = 0
        weight_units = 0
        airgap_um = 0
        speed_um = 0
        energy_units = 0
        peak_mc = -1_000_000
        for reading in readings:
            if not self._is_eligible(reading) or reading.reading_id in seen:
                continue
            seen.add(reading.reading_id)
            thrust_u = self.quantize_to_int(reading.measured_thrust_n)
            w_units = _round_fraction_to_int(self._propulsion_weight_fraction(reading), WEIGHT_SCALE)
            thrust_un += thrust_u
            weighted_un += self._weighted_thrust_units(thrust_u, w_units)
            weight_units += w_units
            airgap_um += self.quantize_to_int(reading.airgap_mm)
            speed_um += self.quantize_to_int(reading.speed_mps)
            energy_units += _round_fraction_to_int(self._flux_energy_fraction(reading), ENERGY_SCALE)
            peak_mc = max(peak_mc, int(round(reading.stator_temp_c * MILLI_SCALE)))
            count += 1
        if count == 0:
            return self.empty_accumulator(sector_id)
        return SegmentAccumulator(
            sector_id=sector_id,
            active_count=count,
            thrust_sum_un=thrust_un,
            weighted_thrust_num=weighted_un,
            weighted_thrust_den=self._scale,
            weight_sum_num=weight_units,
            weight_sum_den=WEIGHT_SCALE,
            airgap_sum_um=airgap_um,
            speed_sum_um=speed_um,
            flux_energy_num=energy_units,
            flux_energy_den=ENERGY_SCALE,
            peak_temp_mc=peak_mc,
            reading_ids=frozenset(seen),
        )

    def reduce_segment(self, segment: SlicedSegment) -> SegmentAccumulator:
        return self.reduce_readings(segment.active_readings, sector_id=segment.sector_id)

    def retract_readings(
        self,
        accumulator: SegmentAccumulator,
        retracted: Sequence[StatorReading],
        remaining_peak_temp_c: float | None = None,
    ) -> tuple[SegmentAccumulator, RetractionDelta]:
        """Subtract exact quantized contributions of retracted late readings."""
        matched: list[StatorReading] = []
        seen: set[str] = set()
        for item in retracted:
            if item.reading_id in accumulator.reading_ids and item.reading_id not in seen and self._is_eligible(item):
                seen.add(item.reading_id)
                matched.append(item)

        if not matched:
            ratio = str(Fraction(accumulator.thrust_sum_un, self._scale))
            return accumulator, RetractionDelta(accumulator.sector_id, (), 0, 0.0, accumulator.active_count, ratio)

        sub = self.reduce_readings(matched, sector_id=accumulator.sector_id)
        rem_count = accumulator.active_count - sub.active_count
        thrust_delta = float(Fraction(-sub.thrust_sum_un, self._scale))
        if rem_count <= 0:
            empty = self.empty_accumulator(accumulator.sector_id)
            return empty, RetractionDelta(
                accumulator.sector_id, tuple(sorted(sub.reading_ids)), sub.active_count, thrust_delta, 0, "0"
            )

        peak_mc = int(round(remaining_peak_temp_c * MILLI_SCALE)) if remaining_peak_temp_c is not None else accumulator.peak_temp_mc
        rem_thrust_un = accumulator.thrust_sum_un - sub.thrust_sum_un
        updated = SegmentAccumulator(
            sector_id=accumulator.sector_id,
            active_count=rem_count,
            thrust_sum_un=rem_thrust_un,
            weighted_thrust_num=accumulator.weighted_thrust_num - sub.weighted_thrust_num,
            weighted_thrust_den=self._scale,
            weight_sum_num=accumulator.weight_sum_num - sub.weight_sum_num,
            weight_sum_den=WEIGHT_SCALE,
            airgap_sum_um=accumulator.airgap_sum_um - sub.airgap_sum_um,
            speed_sum_um=accumulator.speed_sum_um - sub.speed_sum_um,
            flux_energy_num=accumulator.flux_energy_num - sub.flux_energy_num,
            flux_energy_den=ENERGY_SCALE,
            peak_temp_mc=peak_mc,
            reading_ids=accumulator.reading_ids - sub.reading_ids,
        )
        delta = RetractionDelta(
            accumulator.sector_id, tuple(sorted(sub.reading_ids)), sub.active_count,
            thrust_delta, rem_count, str(Fraction(rem_thrust_un, self._scale)),
        )
        return updated, delta

    def finalize(self, accumulator: SegmentAccumulator) -> ReducedSectorThrust:
        """Project exact rational sums to finalized float metrics plus exact ratios."""
        if accumulator.active_count == 0:
            return ReducedSectorThrust(accumulator.sector_id, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "0", "0")

        total_f = Fraction(accumulator.thrust_sum_un, self._scale)
        mean_f = total_f / accumulator.active_count
        wt_f = Fraction(accumulator.weighted_thrust_num, accumulator.weighted_thrust_den)
        ws_f = Fraction(accumulator.weight_sum_num, accumulator.weight_sum_den)
        weighted_ratio = wt_f / ws_f if ws_f > 0 else Fraction(0)
        mean_gap = Fraction(accumulator.airgap_sum_um, self._scale * accumulator.active_count)
        mean_spd = Fraction(accumulator.speed_sum_um, self._scale * accumulator.active_count)
        energy = Fraction(accumulator.flux_energy_num, accumulator.flux_energy_den)
        return ReducedSectorThrust(
            sector_id=accumulator.sector_id,
            active_count=accumulator.active_count,
            total_thrust_n=float(total_f),
            mean_thrust_n=float(mean_f),
            weighted_thrust_n=float(weighted_ratio),
            mean_airgap_mm=float(mean_gap),
            mean_speed_mps=float(mean_spd),
            peak_stator_temp_c=accumulator.peak_temp_mc / MILLI_SCALE,
            flux_energy_j=float(energy),
            exact_thrust_ratio=str(total_f),
            exact_weighted_ratio=str(weighted_ratio),
        )
