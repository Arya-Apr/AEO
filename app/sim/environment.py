from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from app.models import DataSource, RoomConfig, RunConfig


DATASET_DIR = Path(__file__).parent.parent.parent / "dataset"


@dataclass
class RoomRuntimeState:
    room_id: str
    temp_c: float
    occupied: bool
    cooler_on: bool = False
    cumulative_energy_kwh: float = 0.0
    recent_temps: deque[float] = field(default_factory=lambda: deque(maxlen=3))


@dataclass
class EpisodePlan:
    room_configs: list[RoomConfig]
    outdoor_temps_c: np.ndarray      # shape (total_steps,)
    occupancy: np.ndarray             # shape (total_steps, room_count), int8
    thermal_noise_c: np.ndarray       # shape (total_steps, room_count)


# ---------------------------------------------------------------------------
# Synthetic episode generation
# ---------------------------------------------------------------------------

def _build_synthetic_room_configs(config: RunConfig, rng: np.random.Generator) -> list[RoomConfig]:
    configs: list[RoomConfig] = []
    for index in range(config.room_count):
        configs.append(
            RoomConfig(
                room_id=f"room-{index + 1}",
                initial_temp_c=round(config.target_temp_c + rng.normal(1.5, 0.8), 3),
                target_temp_c=config.target_temp_c,
                thermal_loss_rate=round(float(rng.uniform(0.07, 0.14)), 4),
                cooler_gain_rate=round(float(rng.uniform(0.9, 1.8)), 4),
                occupancy_heat_rate=round(float(rng.uniform(0.20, 0.50)), 4),
                cooler_power_kw=round(float(rng.uniform(2.0, 4.0)), 3),
            )
        )
    return configs


def generate_synthetic_episode(config: RunConfig) -> EpisodePlan:
    """Fully synthetic episode: sinusoidal tropical outdoor temps, Markov occupancy."""
    rng = np.random.default_rng(config.seed)
    room_configs = _build_synthetic_room_configs(config, rng)
    total_steps = config.total_steps
    phase = np.linspace(0.0, 2.0 * np.pi, total_steps, endpoint=False)
    # Tropical outdoor: mean 29°C, ±5°C daily swing
    outdoor = 29.0 + 5.0 * np.sin(phase - np.pi / 3.0) + rng.normal(0.0, 0.3, total_steps)
    occupancy = np.zeros((total_steps, config.room_count), dtype=np.int8)
    thermal_noise = rng.normal(0.0, 0.006, (total_steps, config.room_count))
    for room_index in range(config.room_count):
        room_rng = np.random.default_rng(config.seed * 101 + room_index)
        occupied = bool(room_rng.random() > 0.55)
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


# ---------------------------------------------------------------------------
# Dataset-driven episode generation
# ---------------------------------------------------------------------------

def _load_room_csvs() -> list[pd.DataFrame]:
    """Load all available room CSVs, sorted by room number."""
    dfs: list[pd.DataFrame] = []
    for i in range(1, 6):
        path = DATASET_DIR / f"combined_Room{i}.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=["timestamp"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp").sort_index()
            dfs.append(df)
    return dfs


def _calibrate_room_config(
    room_id: str,
    df: pd.DataFrame,
    target_temp_c: float,
    rng: np.random.Generator,
) -> RoomConfig:
    """Derive thermal parameters from real dataset measurements."""
    initial_temp = float(df["air_temperature"].iloc[0])

    # Estimate thermal loss rate from observed passive temperature change
    # when neither cooler nor occupancy is significant (night-time rows)
    try:
        night_rows = df[
            (df["occupant_presence"] == 0)
            & (df["fcu_fan_energy"] < 0.01 if "fcu_fan_energy" in df.columns else True)
            & (df["ahu_fan_energy"] < 0.01 if "ahu_fan_energy" in df.columns else True)
        ].head(50)
        if len(night_rows) >= 5:
            dt_h = 5 / 60.0  # 5-minute intervals
            temp_changes = night_rows["air_temperature"].diff().dropna()
            outdoor_deltas = (
                night_rows["dry_bulb_temp"] - night_rows["air_temperature"]
            ).iloc[1:]
            mask = outdoor_deltas.abs() > 0.5
            if mask.sum() >= 3:
                implied_rate = (temp_changes[mask] / (outdoor_deltas[mask] * dt_h)).median()
                thermal_loss_rate = float(np.clip(implied_rate, 0.06, 0.16))
            else:
                thermal_loss_rate = float(rng.uniform(0.07, 0.12))
        else:
            thermal_loss_rate = float(rng.uniform(0.07, 0.12))
    except Exception:
        thermal_loss_rate = float(rng.uniform(0.07, 0.12))

    return RoomConfig(
        room_id=room_id,
        initial_temp_c=round(initial_temp, 3),
        target_temp_c=target_temp_c,
        thermal_loss_rate=round(thermal_loss_rate, 4),
        cooler_gain_rate=round(float(rng.uniform(0.9, 1.8)), 4),
        occupancy_heat_rate=round(float(rng.uniform(0.20, 0.45)), 4),
        cooler_power_kw=round(float(rng.uniform(2.0, 4.0)), 3),
    )


def load_episode_from_dataset(config: RunConfig) -> EpisodePlan:
    """
    Build an EpisodePlan from real room CSVs.

    - outdoor_temps_c  ← dry_bulb_temp (resampled)
    - occupancy        ← occupant_presence (resampled + forward-filled)
    - room_configs     ← thermally calibrated from each room's CSV
    - For room_count > 5 (available rooms): extra rooms use calibrated synthetic params.
    """
    dfs = _load_room_csvs()
    if not dfs:
        return generate_synthetic_episode(config)

    freq = f"{config.step_seconds}s"
    total_steps = config.total_steps
    rng = np.random.default_rng(config.seed)

    # Resample all dataframes to the requested step frequency
    resampled: list[pd.DataFrame] = []
    for df in dfs:
        rs = df.resample(freq).mean(numeric_only=True).interpolate(method="time").ffill().bfill()
        resampled.append(rs)

    # Outdoor temperature from room 1 (shared atmospheric conditions)
    outdoor_series = resampled[0]["dry_bulb_temp"].values
    if len(outdoor_series) < total_steps:
        # Tile if dataset shorter than requested duration
        repeats = int(np.ceil(total_steps / len(outdoor_series)))
        outdoor_series = np.tile(outdoor_series, repeats)
    outdoor_temps = outdoor_series[:total_steps].astype(float)

    # Occupancy and room configs
    occupancy = np.zeros((total_steps, config.room_count), dtype=np.int8)
    room_configs: list[RoomConfig] = []

    for i in range(config.room_count):
        room_id = f"room-{i + 1}"
        if i < len(resampled):
            df_room = resampled[i]
            occ_values = df_room["occupant_presence"].values.astype(np.int8)
            if len(occ_values) < total_steps:
                repeats = int(np.ceil(total_steps / len(occ_values)))
                occ_values = np.tile(occ_values, repeats)
            occupancy[:, i] = occ_values[:total_steps]
            room_configs.append(
                _calibrate_room_config(room_id, dfs[i], config.target_temp_c, rng)
            )
        else:
            # Extra synthetic room: draw parameters from calibrated range
            base_idx = i % len(resampled)
            occupancy[:, i] = occupancy[:, base_idx]
            room_configs.append(
                RoomConfig(
                    room_id=room_id,
                    initial_temp_c=round(config.target_temp_c + rng.normal(1.5, 0.8), 3),
                    target_temp_c=config.target_temp_c,
                    thermal_loss_rate=round(float(rng.uniform(0.07, 0.14)), 4),
                    cooler_gain_rate=round(float(rng.uniform(0.9, 1.8)), 4),
                    occupancy_heat_rate=round(float(rng.uniform(0.20, 0.45)), 4),
                    cooler_power_kw=round(float(rng.uniform(2.0, 4.0)), 3),
                )
            )

    thermal_noise = rng.normal(0.0, 0.006, (total_steps, config.room_count))
    return EpisodePlan(
        room_configs=room_configs,
        outdoor_temps_c=outdoor_temps,
        occupancy=occupancy,
        thermal_noise_c=thermal_noise.astype(float),
    )


def generate_episode_plan(config: RunConfig) -> EpisodePlan:
    """Entry point: dispatch to dataset or synthetic generation."""
    if config.data_source == DataSource.DATASET:
        try:
            return load_episode_from_dataset(config)
        except Exception:
            pass
    return generate_synthetic_episode(config)


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------

def initialize_runtime_state(room_config: RoomConfig, occupied: bool) -> RoomRuntimeState:
    recent = deque([room_config.initial_temp_c] * 3, maxlen=3)
    return RoomRuntimeState(
        room_id=room_config.room_id,
        temp_c=room_config.initial_temp_c,
        occupied=occupied,
        cooler_on=False,
        recent_temps=recent,
    )


def advance_room_state(
    room_config: RoomConfig,
    room_state: RoomRuntimeState,
    outdoor_temp_c: float,
    occupied: bool,
    cooler_on: bool,
    step_seconds: int,
    thermal_noise_c: float,
) -> float:
    """
    Cooling physics:
      heat_exchange   = thermal_loss_rate × (T_outdoor − T_indoor) × dt   [positive → heats room when outdoor hotter]
      cooling_effect  = cooler_gain_rate  × dt   [removes heat when active]
      occupancy_gain  = occupancy_heat_rate × dt  [body heat]
    Returns energy used in kWh.
    """
    dt_hours = step_seconds / 3600.0
    heat_exchange = room_config.thermal_loss_rate * (outdoor_temp_c - room_state.temp_c) * dt_hours
    cooling_effect = room_config.cooler_gain_rate * dt_hours if cooler_on else 0.0
    occupancy_gain = room_config.occupancy_heat_rate * dt_hours if occupied else 0.0
    next_temp = room_state.temp_c + heat_exchange - cooling_effect + occupancy_gain + thermal_noise_c
    room_state.temp_c = float(next_temp)
    room_state.occupied = occupied
    room_state.cooler_on = cooler_on
    energy_used = room_config.cooler_power_kw * dt_hours if cooler_on else 0.0
    room_state.cumulative_energy_kwh += energy_used
    return float(energy_used)
