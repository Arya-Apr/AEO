from __future__ import annotations

import asyncio
import time
from collections import deque

from fastapi.testclient import TestClient

from app.agents.federated import FLFeatureWindow
from app.agents.summarizer import ZoneSummarizerAgent
from app.eval.metrics import ModeAccumulator, serialized_size_bytes
from app.main import app
from app.models import RawRoomSignal, RunConfig, RunStatus
from app.runtime import ExperimentRun
from app.sim.environment import advance_room_state, generate_episode_plan, initialize_runtime_state


def run_experiment(config: RunConfig) -> ExperimentRun:
    run = ExperimentRun(config)
    asyncio.run(run.execute())
    return run


def test_room_thermal_update_and_occupancy_generation() -> None:
    config = RunConfig(room_count=5, duration_minutes=20, real_time_delay_ms=0, privacy_epochs=0, seed=3)
    plan = generate_episode_plan(config)
    assert 0 < int(plan.occupancy.sum()) < plan.occupancy.size

    room_config = plan.room_configs[0]
    state_off = initialize_runtime_state(room_config, occupied=True)
    state_on = initialize_runtime_state(room_config, occupied=True)
    temp_off_before = state_off.temp_c
    temp_on_before = state_on.temp_c

    advance_room_state(room_config, state_off, outdoor_temp_c=12.0, occupied=True, heater_on=False, step_seconds=10, thermal_noise_c=0.0)
    advance_room_state(room_config, state_on, outdoor_temp_c=12.0, occupied=True, heater_on=True, step_seconds=10, thermal_noise_c=0.0)

    assert state_on.temp_c > state_off.temp_c
    assert state_on.temp_c >= temp_on_before
    assert state_off.temp_c <= temp_off_before


def test_summarizer_thresholds_and_trend() -> None:
    agent = ZoneSummarizerAgent()
    warming_summary = agent.summarize(
        RawRoomSignal(room_id="room-1", step=2, temp_c=20.8, occupied=True, heater_on=False, outdoor_temp_c=10.0),
        target_temp_c=21.0,
        recent_temps=deque([20.2, 20.4, 20.6], maxlen=3),
    )
    cooling_summary = agent.summarize(
        RawRoomSignal(room_id="room-1", step=3, temp_c=19.8, occupied=False, heater_on=False, outdoor_temp_c=10.0),
        target_temp_c=21.0,
        recent_temps=deque([20.6, 20.3, 20.0], maxlen=3),
    )

    assert warming_summary.temp_state == "ok"
    assert warming_summary.trend == "warming"
    assert cooling_summary.temp_state == "cold"
    assert cooling_summary.trend == "cooling"


def test_byte_accounting_and_utility_metrics() -> None:
    raw = RawRoomSignal(room_id="room-1", step=0, temp_c=20.1, occupied=True, heater_on=False, outdoor_temp_c=9.5)
    summary = ZoneSummarizerAgent().summarize(raw, target_temp_c=21.0, recent_temps=deque([19.9, 20.0, 20.0], maxlen=3))
    fl_window = FLFeatureWindow(
        room_id="room-1",
        start_step=0,
        end_step=5,
        feature_names=["temp_c", "occupied", "heater_on", "outdoor_temp_c"],
        features=[[20.1, 1.0, 0.0, 9.5]] * 6,
        weight=6.0,
        local_weight_update=[0.1] * 32,
    )

    raw_bytes = serialized_size_bytes(raw)
    summary_bytes = serialized_size_bytes(summary)
    fl_bytes = serialized_size_bytes(fl_window)

    assert summary_bytes < raw_bytes
    assert summary_bytes < fl_bytes

    accumulator = ModeAccumulator()
    accumulator.record_payload(summary_bytes)
    accumulator.record_comfort(temp_c=20.0, target_temp_c=21.0, occupied=True)
    accumulator.record_comfort(temp_c=22.0, target_temp_c=21.0, occupied=True)
    accumulator.record_energy(0.125)
    metrics = accumulator.as_metrics(mode="aeo_summary", elapsed_minutes=10.0, room_count=5)  # type: ignore[arg-type]

    assert metrics.comfort_error_c == 1.0
    assert metrics.energy_kwh == 0.125
    assert metrics.bytes_per_minute_per_room > 0


def test_seeded_runs_are_deterministic_and_langgraph_commands_cover_all_steps() -> None:
    config = RunConfig(room_count=5, duration_minutes=20, real_time_delay_ms=0, privacy_epochs=0, seed=13)
    run_one = run_experiment(config)
    run_two = run_experiment(config)

    room_id = run_one.plan.room_configs[0].room_id
    assert run_one.mode_runtimes["aeo_summary"].actual_temps_by_room[room_id] == run_two.mode_runtimes["aeo_summary"].actual_temps_by_room[room_id]
    assert run_one.metrics_snapshot().mode_metrics["aeo_summary"].model_dump() == run_two.metrics_snapshot().mode_metrics["aeo_summary"].model_dump()

    total_commands = sum(len(commands) for commands in run_one.mode_runtimes["aeo_summary"].commands_by_room.values())
    assert total_commands == config.total_steps * config.room_count
    assert run_one.status == RunStatus.COMPLETED


def test_api_start_pause_resume_snapshot_metrics_and_trace() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/runs",
            json={
                "room_count": 5,
                "duration_minutes": 30,
                "seed": 17,
                "target_temp_c": 21.0,
                "primary_mode": "aeo_summary",
                "privacy_epochs": 0,
                "real_time_delay_ms": 10,
                "step_seconds": 10,
            },
        )
        assert response.status_code == 200
        run_id = response.json()["run_id"]

        time.sleep(0.08)
        pause_response = client.post(f"/api/runs/{run_id}/pause")
        assert pause_response.status_code == 200
        assert pause_response.json()["status"] == "paused"

        resume_response = client.post(f"/api/runs/{run_id}/resume")
        assert resume_response.status_code == 200
        assert resume_response.json()["status"] in {"running", "completed"}

        deadline = time.time() + 8.0
        final_snapshot = None
        while time.time() < deadline:
            snapshot_response = client.get(f"/api/runs/{run_id}/snapshot")
            assert snapshot_response.status_code == 200
            final_snapshot = snapshot_response.json()
            if final_snapshot["status"] == "completed":
                break
            time.sleep(0.1)

        assert final_snapshot is not None
        assert final_snapshot["status"] == "completed"

        metrics_response = client.get(f"/api/runs/{run_id}/metrics")
        assert metrics_response.status_code == 200
        metrics = metrics_response.json()
        assert metrics["mode_metrics"]["aeo_summary"]["bytes_per_minute_per_room"] < metrics["mode_metrics"]["raw_central"]["bytes_per_minute_per_room"]
        assert metrics["mode_metrics"]["aeo_summary"]["bytes_per_minute_per_room"] < metrics["mode_metrics"]["fl_baseline"]["bytes_per_minute_per_room"]

        trace_response = client.get(f"/api/runs/{run_id}/rooms/room-1/trace?mode=aeo_summary")
        assert trace_response.status_code == 200
        assert len(trace_response.json()["points"]) > 0
