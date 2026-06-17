from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class RoomCoolingEnv(gym.Env):
    """
    Single-room cooling environment for offline RL training.

    RESEARCH PROPERTY — Privacy-preserving observation space:
      The agent receives ONLY the compressed AEO summary:
        [temp_state_norm, trend_norm, occupancy]   ∈ [0, 1]³

      It NEVER observes the raw temperature value, demonstrating that
      an effective control policy can be learned from minimised data alone.

    Action space:  Discrete(2)  →  0 = cooler OFF,  1 = cooler ON
    Reward:        −|temp − setpoint| − energy_weight × kWh_per_step
                   − cycling_penalty (small penalty for switching)
    """

    metadata: dict = {"render_modes": []}

    # Summary encoding maps
    _TEMP_STATE_ENC = {"cold": 0.0, "ok": 0.5, "hot": 1.0}
    _TREND_ENC = {"cooling": 0.0, "steady": 0.5, "warming": 1.0}

    def __init__(
        self,
        outdoor_temps: np.ndarray,
        occupancy: np.ndarray,
        initial_temp: float,
        target_temp: float,
        thermal_loss_rate: float = 0.10,
        cooler_gain_rate: float = 1.2,
        occupancy_heat_rate: float = 0.35,
        cooler_power_kw: float = 2.5,
        step_seconds: int = 300,
        energy_weight: float = 0.05,
        cycling_penalty: float = 0.02,
    ) -> None:
        super().__init__()
        self.outdoor_temps = outdoor_temps.astype(np.float32)
        self.occupancy = occupancy.astype(np.int8)
        self.initial_temp = float(initial_temp)
        self.target_temp = float(target_temp)
        self.thermal_loss_rate = float(thermal_loss_rate)
        self.cooler_gain_rate = float(cooler_gain_rate)
        self.occupancy_heat_rate = float(occupancy_heat_rate)
        self.cooler_power_kw = float(cooler_power_kw)
        self.dt_hours = step_seconds / 3600.0
        self.energy_weight = energy_weight
        self.cycling_penalty = cycling_penalty
        self._max_steps = len(outdoor_temps)

        # Observation: [temp_state_norm, trend_norm, occupancy] ∈ [0, 1]
        self.observation_space = spaces.Box(
            low=np.zeros(3, dtype=np.float32),
            high=np.ones(3, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(2)

        # Internal state (initialised in reset)
        self._step = 0
        self._temp = self.initial_temp
        self._recent: list[float] = [self.initial_temp] * 3
        self._prev_cooler_on = False

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._step = 0
        self._temp = self.initial_temp
        self._recent = [self.initial_temp] * 3
        self._prev_cooler_on = False
        return self._obs(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        cooler_on = bool(int(action))
        idx = min(self._step, self._max_steps - 1)
        outdoor = float(self.outdoor_temps[idx])
        occupied = bool(self.occupancy[idx])

        # Cooling physics
        heat_exchange = self.thermal_loss_rate * (outdoor - self._temp) * self.dt_hours
        cooling_effect = self.cooler_gain_rate * self.dt_hours if cooler_on else 0.0
        occ_gain = self.occupancy_heat_rate * self.dt_hours if occupied else 0.0
        noise = float(self.np_random.normal(0.0, 0.004))
        self._temp += heat_exchange - cooling_effect + occ_gain + noise

        # Update rolling temperature window for trend computation
        self._recent.append(self._temp)
        if len(self._recent) > 3:
            self._recent.pop(0)

        # Reward
        comfort_err = abs(self._temp - self.target_temp)
        energy_kwh = self.cooler_power_kw * self.dt_hours if cooler_on else 0.0
        cycling = self.cycling_penalty if (cooler_on != self._prev_cooler_on) else 0.0
        reward = float(-comfort_err - self.energy_weight * energy_kwh - cycling)

        self._prev_cooler_on = cooler_on
        self._step += 1
        terminated = self._step >= self._max_steps
        return self._obs(), reward, terminated, False, {"temp_c": self._temp}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        """Encode the current state as an AEO summary (privacy-preserving)."""
        delta = self._temp - self.target_temp
        if delta < -0.5:
            ts = 0.0   # cold
        elif delta > 0.5:
            ts = 1.0   # hot
        else:
            ts = 0.5   # ok

        if len(self._recent) >= 2:
            slope = (self._recent[-1] - self._recent[0]) / max(len(self._recent) - 1, 1)
        else:
            slope = 0.0
        if slope > 0.03:
            tr = 1.0   # warming
        elif slope < -0.03:
            tr = 0.0   # cooling
        else:
            tr = 0.5   # steady

        idx = min(self._step, self._max_steps - 1)
        occ = float(self.occupancy[idx])
        return np.array([ts, tr, occ], dtype=np.float32)
