from __future__ import annotations

from collections import deque

from app.models import RawRoomSignal, RoomSummary


class ZoneSummarizerAgent:
    """
    Compresses a raw room signal into a compact 3-field summary.

    The schema is symmetric for both heating and cooling contexts:
      temp_state: cold (over-cooled / too cold)  |  ok  |  hot (under-cooled / too warm)
      trend:      cooling  |  steady  |  warming
      occupancy:  0 or 1

    In a cooling simulation, "hot" means the room needs more cooling,
    "cold" means the cooler has over-shot and should ease off.
    """

    def summarize(
        self,
        signal: RawRoomSignal,
        target_temp_c: float,
        recent_temps: deque[float],
    ) -> RoomSummary:
        delta = signal.temp_c - target_temp_c
        if delta < -0.5:
            temp_state = "cold"
        elif delta > 0.5:
            temp_state = "hot"
        else:
            temp_state = "ok"

        history = list(recent_temps)[-3:] + [signal.temp_c]
        slope = (history[-1] - history[0]) / max(len(history) - 1, 1)
        if slope > 0.03:
            trend = "warming"
        elif slope < -0.03:
            trend = "cooling"
        else:
            trend = "steady"

        return RoomSummary(
            room_id=signal.room_id,
            step=signal.step,
            temp_state=temp_state,
            occupancy=int(signal.occupied),
            trend=trend,
        )
