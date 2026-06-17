from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.models import CoolingCommand, RawRoomSignal, RoomSummary

RL_MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "rl_cooling_policy.zip"


@dataclass
class PolicyDecision:
    cooler_on: bool
    priority: float
    reason: str


class RoomPolicyAgent:
    """
    Rule-based cooling policy.

    Cooling logic (inverse of heating):
      - Turn cooler ON  when temp is above the upper comfort band.
      - Turn cooler OFF when temp is below the lower comfort band.
      - Hysteresis hold in between.
      - Unoccupied rooms use an eco setpoint (target + eco_offset) to save energy.
    """

    def __init__(self, target_temp_c: float) -> None:
        self.target_temp_c = target_temp_c
        self.eco_temp_c = target_temp_c + 1.5  # allow slightly warmer when empty

    def decide_from_raw(self, signal: RawRoomSignal, previous_cooler_on: bool) -> PolicyDecision:
        desired_temp = self.target_temp_c if signal.occupied else self.eco_temp_c
        band = 0.4 if signal.occupied else 0.3
        lower_band = desired_temp - band
        upper_band = desired_temp + band

        if signal.temp_c > upper_band:
            cooler_on = True
            reason = "above_band"
        elif signal.temp_c < lower_band:
            cooler_on = False
            reason = "below_band"
        else:
            cooler_on = previous_cooler_on
            reason = "hysteresis_hold"

        # Priority = how urgently this room needs cooling
        priority = (signal.temp_c - desired_temp) + (1.0 if signal.occupied else 0.0)
        return PolicyDecision(cooler_on=cooler_on, priority=priority, reason=reason)

    def decide_from_summary(self, summary: RoomSummary, previous_cooler_on: bool) -> PolicyDecision:
        if summary.temp_state == "cold":
            # Over-cooled: always stop the cooler
            cooler_on = False
            priority = -1.0
            reason = "summary_cold"
        elif summary.occupancy and summary.temp_state == "hot":
            # Occupied and too warm: must cool
            cooler_on = True
            priority = 2.5 + (0.4 if summary.trend == "warming" else 0.0)
            reason = "occupied_hot"
        elif (not summary.occupancy) and summary.temp_state == "hot":
            # Unoccupied but hot: cool only if warming further
            cooler_on = previous_cooler_on and summary.trend == "warming"
            priority = 0.75
            reason = "eco_cool" if cooler_on else "eco_allow_drift"
        elif summary.temp_state == "ok":
            # Comfortable: keep cooling only if occupied and temperature rising
            cooler_on = previous_cooler_on and summary.occupancy and summary.trend == "warming"
            priority = 1.2 if cooler_on else 0.2
            reason = "maintain" if cooler_on else "within_band"
        else:
            cooler_on = summary.occupancy and summary.trend == "warming"
            priority = 1.0 if cooler_on else 0.0
            reason = "summary_fallback"

        return PolicyDecision(cooler_on=cooler_on, priority=priority, reason=reason)

    def as_command(self, room_id: str, step: int, decision: PolicyDecision) -> CoolingCommand:
        return CoolingCommand(
            room_id=room_id,
            step=step,
            cooler_on=decision.cooler_on,
            reason=decision.reason,
        )


class RLPolicyAgent:
    """
    Wraps a trained Stable-Baselines3 PPO model for inference.

    KEY RESEARCH PROPERTY: The agent observes ONLY the compressed summary
    [temp_state_norm, trend_norm, occupancy] — never the raw temperature.
    This demonstrates that privacy-preserving summarisation does not
    compromise control performance.
    """

    _TEMP_STATE = {"cold": 0.0, "ok": 0.5, "hot": 1.0}
    _TREND = {"cooling": 0.0, "steady": 0.5, "warming": 1.0}

    def __init__(self) -> None:
        self._model: Any | None = None
        self._loaded = False
        self._load_model()

    def _load_model(self) -> None:
        if not RL_MODEL_PATH.exists():
            return
        try:
            from stable_baselines3 import PPO
            self._model = PPO.load(str(RL_MODEL_PATH))
            self._loaded = True
        except Exception:
            self._model = None
            self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _summary_to_obs(self, summary: RoomSummary) -> np.ndarray:
        return np.array(
            [
                self._TEMP_STATE[summary.temp_state],
                self._TREND[summary.trend],
                float(summary.occupancy),
            ],
            dtype=np.float32,
        )

    def decide(self, summary: RoomSummary) -> PolicyDecision:
        if self._model is None:
            # Fallback: rule-based cooling
            cooler_on = summary.temp_state == "hot"
            return PolicyDecision(cooler_on=cooler_on, priority=1.0, reason="rl_fallback")
        obs = self._summary_to_obs(summary)
        action, _ = self._model.predict(obs, deterministic=True)
        cooler_on = bool(int(action))
        priority = 2.0 if cooler_on else 0.0
        return PolicyDecision(cooler_on=cooler_on, priority=priority, reason="rl_policy")

    def as_command(self, room_id: str, step: int, decision: PolicyDecision) -> CoolingCommand:
        return CoolingCommand(
            room_id=room_id,
            step=step,
            cooler_on=decision.cooler_on,
            reason=decision.reason,
        )
