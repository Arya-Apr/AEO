from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from app.models import ComparisonStats, ControllerMode, ModeMetrics


def serialized_size_bytes(model: BaseModel) -> int:
    return len(model.model_dump_json().encode("utf-8"))


@dataclass
class ModeAccumulator:
    payload_bytes: int = 0
    payload_messages: int = 0
    comfort_error_sum: float = 0.0
    comfort_error_count: int = 0
    energy_kwh: float = 0.0
    fedavg_rounds: int = 0

    def record_payload(self, payload_bytes: int) -> None:
        self.payload_bytes += payload_bytes
        self.payload_messages += 1

    def record_comfort(self, temp_c: float, target_temp_c: float, occupied: bool) -> None:
        if occupied:
            self.comfort_error_sum += abs(temp_c - target_temp_c)
            self.comfort_error_count += 1

    def record_energy(self, energy_kwh: float) -> None:
        self.energy_kwh += energy_kwh

    def as_metrics(
        self,
        mode: ControllerMode,
        elapsed_minutes: float,
        room_count: int,
    ) -> ModeMetrics:
        bytes_per_minute_room = 0.0
        if elapsed_minutes > 0 and room_count > 0:
            bytes_per_minute_room = self.payload_bytes / elapsed_minutes / room_count
        comfort_error = 0.0
        if self.comfort_error_count > 0:
            comfort_error = self.comfort_error_sum / self.comfort_error_count
        return ModeMetrics(
            mode=mode,
            payload_bytes=self.payload_bytes,
            payload_messages=self.payload_messages,
            bytes_per_minute_per_room=round(bytes_per_minute_room, 4),
            comfort_error_c=round(comfort_error, 4),
            energy_kwh=round(self.energy_kwh, 4),
            fedavg_rounds=self.fedavg_rounds,
        )


def build_comparison(mode_metrics: dict[str, ModeMetrics]) -> ComparisonStats:
    raw = mode_metrics.get(ControllerMode.RAW_CENTRAL.value)
    summary = mode_metrics.get(ControllerMode.AEO_SUMMARY.value)
    fl = mode_metrics.get(ControllerMode.FL_BASELINE.value)

    summary_vs_raw = None
    summary_vs_fl = None
    if raw and raw.bytes_per_minute_per_room > 0:
        summary_vs_raw = (1.0 - summary.bytes_per_minute_per_room / raw.bytes_per_minute_per_room) * 100.0
    if fl and fl.bytes_per_minute_per_room > 0:
        summary_vs_fl = (1.0 - summary.bytes_per_minute_per_room / fl.bytes_per_minute_per_room) * 100.0

    return ComparisonStats(
        summary_vs_raw_reduction_pct=round(summary_vs_raw, 2) if summary_vs_raw is not None else None,
        summary_vs_fl_reduction_pct=round(summary_vs_fl, 2) if summary_vs_fl is not None else None,
    )
