from __future__ import annotations

from dataclasses import dataclass, field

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
    # Age of Information: steps elapsed since last summary was sent
    aoi_sum: float = 0.0
    aoi_count: int = 0
    # Orchestration latency (ms) per step
    latency_ms_sum: float = 0.0
    latency_ms_count: int = 0

    def record_payload(self, payload_bytes: int) -> None:
        self.payload_bytes += payload_bytes
        self.payload_messages += 1

    def record_comfort(self, temp_c: float, target_temp_c: float, occupied: bool) -> None:
        if occupied:
            self.comfort_error_sum += abs(temp_c - target_temp_c)
            self.comfort_error_count += 1

    def record_energy(self, energy_kwh: float) -> None:
        self.energy_kwh += energy_kwh

    def record_aoi(self, steps_since_last_send: float) -> None:
        self.aoi_sum += steps_since_last_send
        self.aoi_count += 1

    def record_latency(self, latency_ms: float) -> None:
        self.latency_ms_sum += latency_ms
        self.latency_ms_count += 1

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
        aoi_mean = 0.0
        if self.aoi_count > 0:
            aoi_mean = self.aoi_sum / self.aoi_count
        latency_mean = 0.0
        if self.latency_ms_count > 0:
            latency_mean = self.latency_ms_sum / self.latency_ms_count
        return ModeMetrics(
            mode=mode,
            payload_bytes=self.payload_bytes,
            payload_messages=self.payload_messages,
            bytes_per_minute_per_room=round(bytes_per_minute_room, 4),
            comfort_error_c=round(comfort_error, 4),
            energy_kwh=round(self.energy_kwh, 4),
            fedavg_rounds=self.fedavg_rounds,
            aoi_mean_steps=round(aoi_mean, 2),
            orchestration_latency_ms=round(latency_mean, 3),
        )


def build_comparison(mode_metrics: dict[str, ModeMetrics]) -> ComparisonStats:
    raw = mode_metrics.get(ControllerMode.RAW_CENTRAL.value)
    summary = mode_metrics.get(ControllerMode.AEO_SUMMARY.value)
    fl = mode_metrics.get(ControllerMode.FL_BASELINE.value)
    rl = mode_metrics.get(ControllerMode.RL_SUMMARY.value)

    summary_vs_raw = None
    summary_vs_fl = None
    rl_vs_rule = None

    if raw and summary and raw.bytes_per_minute_per_room > 0:
        summary_vs_raw = (
            1.0 - summary.bytes_per_minute_per_room / raw.bytes_per_minute_per_room
        ) * 100.0

    if fl and summary and fl.bytes_per_minute_per_room > 0:
        summary_vs_fl = (
            1.0 - summary.bytes_per_minute_per_room / fl.bytes_per_minute_per_room
        ) * 100.0

    if rl and summary:
        # Positive means RL achieved lower comfort error than rule-based AEO
        rl_vs_rule = summary.comfort_error_c - rl.comfort_error_c

    return ComparisonStats(
        summary_vs_raw_reduction_pct=round(summary_vs_raw, 2) if summary_vs_raw is not None else None,
        summary_vs_fl_reduction_pct=round(summary_vs_fl, 2) if summary_vs_fl is not None else None,
        rl_vs_rule_comfort_delta_c=round(rl_vs_rule, 4) if rl_vs_rule is not None else None,
    )
