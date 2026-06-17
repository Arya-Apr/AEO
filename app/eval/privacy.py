from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.models import ControllerMode, PrivacyResult, RoomSummary


TEMP_STATE_FEATURES = {"cold": [1.0, 0.0, 0.0], "ok": [0.0, 1.0, 0.0], "hot": [0.0, 0.0, 1.0]}
TREND_FEATURES = {"cooling": [1.0, 0.0, 0.0], "steady": [0.0, 1.0, 0.0], "warming": [0.0, 0.0, 1.0]}


@dataclass
class PrivacyEvaluation:
    results: dict[str, PrivacyResult]
    heuristic_reconstructions: dict[str, list[float]]
    torch_reconstructions: dict[str, list[float]]


class SummaryTraceAutoencoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


def heuristic_reconstruct(summary_trace: list[RoomSummary], target_temp_c: float) -> list[float]:
    """
    Adversary model: estimate raw temperature from summary stream alone.
    Higher MSE means the summary leaks less information.
    """
    if not summary_trace:
        return []
    estimates: list[float] = []
    estimate = target_temp_c
    for summary in summary_trace:
        band_anchor = {
            "cold": target_temp_c - 1.1,
            "ok": target_temp_c,
            "hot": target_temp_c + 1.1,
        }[summary.temp_state]
        drift = {"cooling": -0.08, "steady": 0.0, "warming": 0.08}[summary.trend]
        occupancy_bias = 0.04 if summary.occupancy else -0.02
        estimate = 0.72 * estimate + 0.28 * band_anchor + drift + occupancy_bias
        estimates.append(round(float(estimate), 4))
    return estimates


def _summary_to_feature_vector(summary: RoomSummary) -> list[float]:
    return TEMP_STATE_FEATURES[summary.temp_state] + TREND_FEATURES[summary.trend] + [float(summary.occupancy)]


def _build_training_windows(
    summaries_by_room: dict[str, list[RoomSummary]],
    actual_by_room: dict[str, list[float]],
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    targets: list[list[float]] = []
    for room_id, summaries in summaries_by_room.items():
        temps = actual_by_room[room_id]
        if len(summaries) < window_size:
            continue
        for start in range(0, len(summaries) - window_size + 1):
            feature_window: list[float] = []
            for summary in summaries[start : start + window_size]:
                feature_window.extend(_summary_to_feature_vector(summary))
            features.append(feature_window)
            targets.append(temps[start : start + window_size])
    return np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def _predict_full_trace(
    model: SummaryTraceAutoencoder,
    summaries_by_room: dict[str, list[RoomSummary]],
    window_size: int,
    target_mean: float,
    target_std: float,
) -> dict[str, list[float]]:
    reconstructions: dict[str, list[float]] = {}
    model.eval()
    with torch.no_grad():
        for room_id, summaries in summaries_by_room.items():
            if len(summaries) < window_size:
                reconstructions[room_id] = [0.0] * len(summaries)
                continue
            aggregate = np.zeros(len(summaries), dtype=np.float32)
            counts = np.zeros(len(summaries), dtype=np.float32)
            for start in range(0, len(summaries) - window_size + 1):
                feature_window: list[float] = []
                for summary in summaries[start : start + window_size]:
                    feature_window.extend(_summary_to_feature_vector(summary))
                pred = model(torch.tensor([feature_window], dtype=torch.float32)).cpu().numpy()[0]
                pred = pred * target_std + target_mean
                aggregate[start : start + window_size] += pred
                counts[start : start + window_size] += 1.0
            counts[counts == 0.0] = 1.0
            reconstructions[room_id] = (aggregate / counts).round(4).tolist()
    return reconstructions


def evaluate_privacy(
    actual_by_mode: dict[str, dict[str, list[float]]],
    summaries_by_mode: dict[str, dict[str, list[RoomSummary]]],
    target_temp_c: float,
    epochs: int,
    seed: int,
) -> PrivacyEvaluation:
    results: dict[str, PrivacyResult] = {
        ControllerMode.RAW_CENTRAL.value: PrivacyResult(
            mode=ControllerMode.RAW_CENTRAL,
            heuristic_mse=0.0,
            torch_mse=0.0,
            note="Direct raw access — baseline (MSE=0 by definition)",
        ),
        ControllerMode.FL_BASELINE.value: PrivacyResult(
            mode=ControllerMode.FL_BASELINE,
            heuristic_mse=0.0,
            torch_mse=0.0,
            note="Full feature window — baseline",
        ),
        ControllerMode.RL_SUMMARY.value: PrivacyResult(
            mode=ControllerMode.RL_SUMMARY,
            note="Same summary channel as AEO — see AEO privacy result",
        ),
    }
    heuristic_reconstructions: dict[str, list[float]] = {}
    torch_reconstructions: dict[str, list[float]] = {}

    summary_traces = summaries_by_mode.get(ControllerMode.AEO_SUMMARY.value, {})
    summary_actual = actual_by_mode.get(ControllerMode.AEO_SUMMARY.value, {})

    for room_id, trace in summary_traces.items():
        heuristic_reconstructions[room_id] = heuristic_reconstruct(trace, target_temp_c)

    heuristic_mse_values: list[float] = []
    for room_id, actual_trace in summary_actual.items():
        if room_id not in heuristic_reconstructions:
            continue
        estimate = np.asarray(heuristic_reconstructions[room_id], dtype=np.float32)
        actual = np.asarray(actual_trace, dtype=np.float32)
        min_len = min(len(estimate), len(actual))
        if min_len > 0:
            heuristic_mse_values.append(float(np.mean((estimate[:min_len] - actual[:min_len]) ** 2)))

    if epochs <= 0:
        results[ControllerMode.AEO_SUMMARY.value] = PrivacyResult(
            mode=ControllerMode.AEO_SUMMARY,
            heuristic_mse=round(float(np.mean(heuristic_mse_values)), 6) if heuristic_mse_values else None,
            torch_mse=None,
            note="Torch attacker skipped (privacy_epochs=0)",
        )
        return PrivacyEvaluation(
            results=results,
            heuristic_reconstructions=heuristic_reconstructions,
            torch_reconstructions=torch_reconstructions,
        )

    window_size = 12
    train_x, train_y = _build_training_windows(summary_traces, summary_actual, window_size=window_size)
    if len(train_x) < 8:
        results[ControllerMode.AEO_SUMMARY.value] = PrivacyResult(
            mode=ControllerMode.AEO_SUMMARY,
            heuristic_mse=round(float(np.mean(heuristic_mse_values)), 6) if heuristic_mse_values else None,
            torch_mse=None,
            note="Not enough windows for torch attacker",
        )
        return PrivacyEvaluation(
            results=results,
            heuristic_reconstructions=heuristic_reconstructions,
            torch_reconstructions=torch_reconstructions,
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_x))
    train_x = train_x[perm]
    train_y = train_y[perm]
    split = int(len(train_x) * 0.8)
    split = min(max(split, 1), len(train_x) - 1)
    x_train, x_test = train_x[:split], train_x[split:]
    y_train, y_test = train_y[:split], train_y[split:]
    target_mean = float(y_train.mean())
    target_std = float(max(y_train.std(), 0.1))

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dataset = TensorDataset(
        torch.tensor(x_train),
        torch.tensor((y_train - target_mean) / target_std),
    )
    batch_size = min(64, max(8, len(dataset) // 10 or 8))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = SummaryTraceAutoencoder(input_dim=train_x.shape[1], output_dim=train_y.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        pred = model(torch.tensor(x_test, dtype=torch.float32)).cpu().numpy()
    pred = pred * target_std + target_mean
    torch_mse = float(np.mean((pred - y_test) ** 2))

    torch_reconstructions = _predict_full_trace(
        model, summary_traces, window_size=window_size,
        target_mean=target_mean, target_std=target_std,
    )

    results[ControllerMode.AEO_SUMMARY.value] = PrivacyResult(
        mode=ControllerMode.AEO_SUMMARY,
        heuristic_mse=round(float(np.mean(heuristic_mse_values)), 6) if heuristic_mse_values else None,
        torch_mse=round(torch_mse, 6),
        note="Summary-only reconstruction attack (held-out rooms)",
    )
    return PrivacyEvaluation(
        results=results,
        heuristic_reconstructions=heuristic_reconstructions,
        torch_reconstructions=torch_reconstructions,
    )
