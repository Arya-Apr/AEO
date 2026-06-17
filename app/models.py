from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ControllerMode(str, Enum):
    RAW_CENTRAL = "raw_central"
    AEO_SUMMARY = "aeo_summary"
    FL_BASELINE = "fl_baseline"
    RL_SUMMARY = "rl_summary"


class DataSource(str, Enum):
    SYNTHETIC = "synthetic"
    DATASET = "dataset"


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    EVALUATING_PRIVACY = "evaluating_privacy"
    COMPLETED = "completed"
    FAILED = "failed"


class RoomConfig(BaseModel):
    room_id: str
    initial_temp_c: float
    target_temp_c: float
    thermal_loss_rate: float = 0.10
    cooler_gain_rate: float = 1.2
    occupancy_heat_rate: float = 0.35
    cooler_power_kw: float = 2.5


class RunConfig(BaseModel):
    room_count: int = Field(default=5, ge=1, le=10)
    duration_minutes: int = Field(default=1440, ge=10, le=10080)
    step_seconds: int = Field(default=300, ge=60, le=3600)
    seed: int = Field(default=7, ge=0)
    target_temp_c: float = Field(default=25.0, ge=18.0, le=30.0)
    primary_mode: ControllerMode = ControllerMode.RL_SUMMARY
    real_time_delay_ms: int = Field(default=5, ge=0, le=500)
    privacy_epochs: int = Field(default=18, ge=0, le=200)
    data_source: DataSource = DataSource.DATASET

    @property
    def total_steps(self) -> int:
        return int(self.duration_minutes * 60 / self.step_seconds)


class RawRoomSignal(BaseModel):
    room_id: str
    step: int
    temp_c: float
    occupied: bool
    cooler_on: bool
    outdoor_temp_c: float


class RoomSummary(BaseModel):
    room_id: str
    step: int
    temp_state: Literal["cold", "ok", "hot"]
    occupancy: int
    trend: Literal["warming", "steady", "cooling"]


class CoolingCommand(BaseModel):
    room_id: str
    step: int
    cooler_on: bool
    reason: str


class RoomLiveState(BaseModel):
    room_id: str
    temp_c: float
    occupied: bool
    cooler_on: bool
    temp_state: Literal["cold", "ok", "hot"]
    trend: Literal["warming", "steady", "cooling"]
    target_temp_c: float


class ModeMetrics(BaseModel):
    mode: ControllerMode
    payload_bytes: int
    payload_messages: int
    bytes_per_minute_per_room: float
    comfort_error_c: float
    energy_kwh: float
    fedavg_rounds: int = 0
    aoi_mean_steps: float = 0.0
    orchestration_latency_ms: float = 0.0


class PrivacyResult(BaseModel):
    mode: ControllerMode
    heuristic_mse: float | None = None
    torch_mse: float | None = None
    note: str | None = None


class ComparisonStats(BaseModel):
    summary_vs_raw_reduction_pct: float | None = None
    summary_vs_fl_reduction_pct: float | None = None
    rl_vs_rule_comfort_delta_c: float | None = None


class RunMetrics(BaseModel):
    run_id: str
    status: RunStatus
    primary_mode: ControllerMode
    mode_metrics: dict[str, ModeMetrics]
    privacy: dict[str, PrivacyResult]
    comparison: ComparisonStats | None = None
    error: str | None = None


class RunSnapshot(BaseModel):
    run_id: str
    status: RunStatus
    primary_mode: ControllerMode
    current_step: int
    total_steps: int
    simulated_minutes: float
    rooms: list[RoomLiveState]
    metrics: RunMetrics
    available_modes: list[ControllerMode]
    rl_model_loaded: bool = False
    data_source: DataSource = DataSource.SYNTHETIC
    error: str | None = None


class RoomTracePoint(BaseModel):
    step: int
    minute: float
    actual_temp_c: float
    heuristic_temp_c: float | None = None
    torch_temp_c: float | None = None
    occupied: bool
    cooler_on: bool
    temp_state: str
    trend: str


class RoomTraceResponse(BaseModel):
    run_id: str
    room_id: str
    mode: ControllerMode
    points: list[RoomTracePoint]
