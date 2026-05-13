from __future__ import annotations

from dataclasses import dataclass

from app.models import HeaterCommand, RawRoomSignal, RoomSummary


@dataclass
class PolicyDecision:
    heater_on: bool
    priority: float
    reason: str


class RoomPolicyAgent:
    def __init__(self, target_temp_c: float) -> None:
        self.target_temp_c = target_temp_c
        self.eco_temp_c = target_temp_c - 1.8

    def decide_from_raw(self, signal: RawRoomSignal, previous_heater_on: bool) -> PolicyDecision:
        desired_temp = self.target_temp_c if signal.occupied else self.eco_temp_c
        lower_band = desired_temp - (0.35 if signal.occupied else 0.45)
        upper_band = desired_temp + (0.35 if signal.occupied else 0.15)

        if signal.temp_c < lower_band:
            heater_on = True
            reason = "below_band"
        elif signal.temp_c > upper_band:
            heater_on = False
            reason = "above_band"
        else:
            heater_on = previous_heater_on
            reason = "hysteresis_hold"

        priority = (desired_temp - signal.temp_c) + (1.0 if signal.occupied else 0.0)
        return PolicyDecision(heater_on=heater_on, priority=priority, reason=reason)

    def decide_from_summary(self, summary: RoomSummary, previous_heater_on: bool) -> PolicyDecision:
        if summary.temp_state == "hot":
            heater_on = False
            priority = -1.0
            reason = "summary_hot"
        elif summary.occupancy and summary.temp_state == "cold":
            heater_on = True
            priority = 2.5 + (0.4 if summary.trend == "cooling" else 0.0)
            reason = "occupied_cold"
        elif (not summary.occupancy) and summary.temp_state == "cold":
            heater_on = previous_heater_on and summary.trend != "warming"
            priority = 0.75
            reason = "eco_background_heat" if heater_on else "eco_allow_drift"
        elif summary.temp_state == "ok":
            heater_on = previous_heater_on and summary.occupancy and summary.trend == "cooling"
            priority = 1.2 if heater_on else 0.2
            reason = "maintain" if heater_on else "within_band"
        else:
            heater_on = summary.occupancy and summary.trend == "cooling"
            priority = 1.0 if heater_on else 0.0
            reason = "summary_fallback"

        return PolicyDecision(heater_on=heater_on, priority=priority, reason=reason)

    def as_command(self, room_id: str, step: int, decision: PolicyDecision) -> HeaterCommand:
        return HeaterCommand(room_id=room_id, step=step, heater_on=decision.heater_on, reason=decision.reason)
