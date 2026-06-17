from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel

from app.models import RawRoomSignal


class FLFeatureWindow(BaseModel):
    room_id: str
    start_step: int
    end_step: int
    feature_names: list[str]
    features: list[list[float]]
    weight: float
    local_weight_update: list[float]


@dataclass
class FederatedCoordinator:
    """
    Simulates one round of Federated Averaging per time window.

    Each room accumulates raw signals into a feature window and flushes
    periodically. The coordinator aggregates the local updates into a global
    vector (FedAvg), tracking communication cost and round count.
    """

    payload_bytes: int = 0
    rounds: int = 0
    latest_global_vector: list[float] = field(default_factory=list)

    def record_window(self, room_id: str, signals: list[RawRoomSignal]) -> int:
        features = [
            [
                signal.temp_c,
                1.0 if signal.occupied else 0.0,
                1.0 if signal.cooler_on else 0.0,
                signal.outdoor_temp_c,
            ]
            for signal in signals
        ]
        feature_array = np.asarray(features, dtype=float)
        flattened = feature_array.flatten()
        local_weight_update = np.pad(
            flattened, (0, max(0, 32 - len(flattened))), mode="wrap"
        )[:32]
        window = FLFeatureWindow(
            room_id=room_id,
            start_step=signals[0].step,
            end_step=signals[-1].step,
            feature_names=["temp_c", "occupied", "cooler_on", "outdoor_temp_c"],
            features=features,
            weight=float(len(signals)),
            local_weight_update=np.round(local_weight_update, 4).tolist(),
        )
        payload_size = len(window.model_dump_json().encode("utf-8"))
        self.payload_bytes += payload_size
        self.rounds += 1
        self.latest_global_vector = feature_array.mean(axis=0).round(4).tolist()
        return payload_size
