from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from app.models import RoomConfig, RunConfig


@dataclass
class RoomRuntimeState:
    room_id: str
    temp_c: float
    occupied: bool
    heater_on: bool = False
    cumulative_energy_kwh: float = 0.0
    recent_temps: deque[float] = field(default_factory=lambda: deque(maxlen=3))


@dataclass
class EpisodePlan:
    room_configs: list[RoomConfig]
    outdoor_temps_c: np.ndarray
    occupancy: np.ndarray
    thermal_noise_c: np.ndarray


def build_room_configs(config: RunConfig, rng: np.random.Generator) -> list[RoomConfig]:
    room_configs: list[RoomConfig] = []
    for index in range(config.room_count):
        room_configs.append(
            RoomConfig(
                room_id=f"room-{index + 1}",
                initial_temp_c=round(config.target_temp_c + rng.normal(0.0, 1.2), 3),
                target_temp_c=config.target_temp_c,
                thermal_loss_rate=round(float(rng.uniform(0.14, 0.23)), 4),
                heater_gain_rate=round(float(rng.uniform(2.7, 3.4)), 4),
                occupancy_heat_rate=round(float(rng.uniform(0.25, 0.6)), 4),
                heater_power_kw=round(float(rng.uniform(1.2, 1.8)), 3),
            )
        )
    return room_configs


def generate_episode_plan(config: RunConfig) -> EpisodePlan:
    rng = np.random.default_rng(config.seed)
    room_configs = build_room_configs(config, rng)
    total_steps = config.total_steps
    phase = np.linspace(0.0, 2.0 * np.pi, total_steps, endpoint=False)
    outdoor = 9.5 + 3.8 * np.sin(phase - np.pi / 3.0) + rng.normal(0.0, 0.18, total_steps)
    occupancy = np.zeros((total_steps, config.room_count), dtype=np.int8)
    thermal_noise = rng.normal(0.0, 0.006, (total_steps, config.room_count))

    for room_index in range(config.room_count):
        room_rng = np.random.default_rng(config.seed * 101 + room_index)
        occupied = bool(room_rng.random() > 0.45)
        stay_rate = float(room_rng.uniform(0.955, 0.985))
        enter_rate = float(room_rng.uniform(0.012, 0.05))
        for step in range(total_steps):
            if occupied:
                occupied = room_rng.random() < stay_rate
            else:
                occupied = room_rng.random() < enter_rate
            occupancy[step, room_index] = int(occupied)

    return EpisodePlan(
        room_configs=room_configs,
        outdoor_temps_c=outdoor.astype(float),
        occupancy=occupancy,
        thermal_noise_c=thermal_noise.astype(float),
    )


def initialize_runtime_state(room_config: RoomConfig, occupied: bool) -> RoomRuntimeState:
    recent = deque([room_config.initial_temp_c] * 3, maxlen=3)
    return RoomRuntimeState(
        room_id=room_config.room_id,
        temp_c=room_config.initial_temp_c,
        occupied=occupied,
        heater_on=False,
        recent_temps=recent,
    )


def advance_room_state(
    room_config: RoomConfig,
    room_state: RoomRuntimeState,
    outdoor_temp_c: float,
    occupied: bool,
    heater_on: bool,
    step_seconds: int,
    thermal_noise_c: float,
) -> float:
    dt_hours = step_seconds / 3600.0
    loss = room_config.thermal_loss_rate * (outdoor_temp_c - room_state.temp_c) * dt_hours
    heating = room_config.heater_gain_rate * dt_hours if heater_on else 0.0
    occupancy_gain = room_config.occupancy_heat_rate * dt_hours if occupied else 0.0
    next_temp = room_state.temp_c + loss + heating + occupancy_gain + thermal_noise_c
    room_state.temp_c = float(next_temp)
    room_state.occupied = occupied
    room_state.heater_on = heater_on
    energy_used = room_config.heater_power_kw * dt_hours if heater_on else 0.0
    room_state.cumulative_energy_kwh += energy_used
    return float(energy_used)
