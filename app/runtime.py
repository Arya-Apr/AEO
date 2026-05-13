from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from app.agents.federated import FederatedCoordinator
from app.agents.orchestrator import AEOOrchestratorGraph
from app.agents.policy import RoomPolicyAgent
from app.agents.summarizer import ZoneSummarizerAgent
from app.eval.metrics import ModeAccumulator, build_comparison, serialized_size_bytes
from app.eval.privacy import PrivacyEvaluation, evaluate_privacy
from app.models import (
    ComparisonStats,
    ControllerMode,
    HeaterCommand,
    PrivacyResult,
    RawRoomSignal,
    RoomLiveState,
    RoomSummary,
    RoomTracePoint,
    RoomTraceResponse,
    RunConfig,
    RunMetrics,
    RunSnapshot,
    RunStatus,
)
from app.sim.environment import (
    EpisodePlan,
    RoomRuntimeState,
    advance_room_state,
    generate_episode_plan,
    initialize_runtime_state,
)


@dataclass
class TraceSample:
    step: int
    minute: float
    actual_temp_c: float
    occupied: bool
    heater_on: bool
    temp_state: str
    trend: str


@dataclass
class ModeRuntime:
    mode: ControllerMode
    room_states: dict[str, RoomRuntimeState]
    metrics: ModeAccumulator = field(default_factory=ModeAccumulator)
    latest_signals: dict[str, RawRoomSignal] = field(default_factory=dict)
    latest_summaries: dict[str, RoomSummary] = field(default_factory=dict)
    traces: dict[str, list[TraceSample]] = field(default_factory=lambda: defaultdict(list))
    summaries_by_room: dict[str, list[RoomSummary]] = field(default_factory=lambda: defaultdict(list))
    actual_temps_by_room: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    commands_by_room: dict[str, list[HeaterCommand]] = field(default_factory=lambda: defaultdict(list))
    signal_windows: dict[str, list[RawRoomSignal]] = field(default_factory=lambda: defaultdict(list))
    federated: FederatedCoordinator | None = None


class ExperimentRun:
    def __init__(self, config: RunConfig) -> None:
        self.run_id = uuid.uuid4().hex[:12]
        self.config = config
        self.status = RunStatus.PENDING
        self.error: str | None = None
        self.plan: EpisodePlan = generate_episode_plan(config)
        self.summarizer = ZoneSummarizerAgent()
        self.room_policy = RoomPolicyAgent(target_temp_c=config.target_temp_c)
        self.orchestrator = AEOOrchestratorGraph(target_temp_c=config.target_temp_c)
        self.mode_runtimes = self._build_mode_runtimes()
        self.privacy_results: dict[str, PrivacyResult] = {
            ControllerMode.RAW_CENTRAL.value: PrivacyResult(
                mode=ControllerMode.RAW_CENTRAL,
                note="Pending run completion",
            ),
            ControllerMode.AEO_SUMMARY.value: PrivacyResult(
                mode=ControllerMode.AEO_SUMMARY,
                note="Pending run completion",
            ),
            ControllerMode.FL_BASELINE.value: PrivacyResult(
                mode=ControllerMode.FL_BASELINE,
                note="Pending run completion",
            ),
        }
        self.heuristic_reconstructions: dict[str, list[float]] = {}
        self.torch_reconstructions: dict[str, list[float]] = {}
        self.steps_processed = 0
        self.pause_gate = asyncio.Event()
        self.pause_gate.set()
        self.task: asyncio.Task[None] | None = None

    def _build_mode_runtimes(self) -> dict[str, ModeRuntime]:
        runtimes: dict[str, ModeRuntime] = {}
        initial_occupancy = self.plan.occupancy[0]
        for mode in ControllerMode:
            room_states = {
                room_config.room_id: initialize_runtime_state(
                    room_config,
                    occupied=bool(initial_occupancy[index]),
                )
                for index, room_config in enumerate(self.plan.room_configs)
            }
            runtimes[mode.value] = ModeRuntime(
                mode=mode,
                room_states=room_states,
                federated=FederatedCoordinator() if mode == ControllerMode.FL_BASELINE else None,
            )
        return runtimes

    def launch(self) -> None:
        self.task = asyncio.create_task(self.execute(), name=f"aeo-run-{self.run_id}")

    async def execute(self) -> None:
        self.status = RunStatus.RUNNING
        try:
            for step in range(self.config.total_steps):
                await self.pause_gate.wait()
                outdoor_temp_c = float(self.plan.outdoor_temps_c[step])
                for mode in ControllerMode:
                    runtime = self.mode_runtimes[mode.value]
                    signals, summaries = self._collect_observations(runtime, step, outdoor_temp_c)
                    self._record_communication(runtime, signals, summaries)
                    commands = self._decide_commands(runtime.mode, step, signals, summaries)
                    self._apply_step(runtime, step, outdoor_temp_c, signals, summaries, commands)
                self.steps_processed = step + 1
                if self.config.real_time_delay_ms > 0:
                    await asyncio.sleep(self.config.real_time_delay_ms / 1000.0)

            self.status = RunStatus.EVALUATING_PRIVACY
            privacy = await asyncio.to_thread(
                evaluate_privacy,
                self._actual_by_mode(),
                self._summaries_by_mode(),
                self.config.target_temp_c,
                self.config.privacy_epochs,
                self.config.seed,
            )
            self._apply_privacy_results(privacy)
            self.status = RunStatus.COMPLETED
        except Exception as exc:  # pragma: no cover - surfaced via API snapshot
            self.error = str(exc)
            self.status = RunStatus.FAILED

    def _collect_observations(
        self,
        runtime: ModeRuntime,
        step: int,
        outdoor_temp_c: float,
    ) -> tuple[list[RawRoomSignal], list[RoomSummary]]:
        signals: list[RawRoomSignal] = []
        summaries: list[RoomSummary] = []
        for room_index, room_config in enumerate(self.plan.room_configs):
            room_state = runtime.room_states[room_config.room_id]
            occupied = bool(self.plan.occupancy[step, room_index])
            signal = RawRoomSignal(
                room_id=room_config.room_id,
                step=step,
                temp_c=round(room_state.temp_c, 4),
                occupied=occupied,
                heater_on=room_state.heater_on,
                outdoor_temp_c=round(outdoor_temp_c, 4),
            )
            summary = self.summarizer.summarize(signal, room_config.target_temp_c, room_state.recent_temps)
            signals.append(signal)
            summaries.append(summary)
        return signals, summaries

    def _record_communication(
        self,
        runtime: ModeRuntime,
        signals: list[RawRoomSignal],
        summaries: list[RoomSummary],
    ) -> None:
        if runtime.mode == ControllerMode.RAW_CENTRAL:
            for signal in signals:
                runtime.metrics.record_payload(serialized_size_bytes(signal))
        elif runtime.mode == ControllerMode.AEO_SUMMARY:
            for summary in summaries:
                runtime.metrics.record_payload(serialized_size_bytes(summary))

    def _decide_commands(
        self,
        mode: ControllerMode,
        step: int,
        signals: list[RawRoomSignal],
        summaries: list[RoomSummary],
    ) -> list[HeaterCommand]:
        if mode == ControllerMode.AEO_SUMMARY:
            previous = {
                signal.room_id: self.mode_runtimes[mode.value].room_states[signal.room_id].heater_on
                for signal in signals
            }
            return self.orchestrator.run_step(step=step, summaries=summaries, previous_commands=previous)

        if mode == ControllerMode.FL_BASELINE:
            commands: list[HeaterCommand] = []
            for signal in signals:
                previous = self.mode_runtimes[mode.value].room_states[signal.room_id].heater_on
                decision = self.room_policy.decide_from_raw(signal, previous_heater_on=previous)
                commands.append(self.room_policy.as_command(signal.room_id, step, decision))
            return commands

        desired: list[tuple[float, HeaterCommand]] = []
        keep_off: list[HeaterCommand] = []
        for signal in signals:
            previous = self.mode_runtimes[mode.value].room_states[signal.room_id].heater_on
            decision = self.room_policy.decide_from_raw(signal, previous_heater_on=previous)
            command = self.room_policy.as_command(signal.room_id, step, decision)
            if decision.heater_on:
                desired.append((decision.priority, command))
            else:
                keep_off.append(command)

        occupied_count = sum(signal.occupied for signal in signals)
        heating_candidates = len(desired)
        budget = min(len(signals), max(2, occupied_count + max(1, heating_candidates // 2)))
        desired.sort(key=lambda item: item[0], reverse=True)
        approved_ids = {command.room_id for _, command in desired[:budget]}
        commands = [
            HeaterCommand(
                room_id=command.room_id,
                step=command.step,
                heater_on=command.room_id in approved_ids,
                reason=command.reason if command.room_id in approved_ids else "budget_limited",
            )
            for _, command in desired
        ]
        commands.extend(keep_off)
        commands.sort(key=lambda item: item.room_id)
        return commands

    def _apply_step(
        self,
        runtime: ModeRuntime,
        step: int,
        outdoor_temp_c: float,
        signals: list[RawRoomSignal],
        summaries: list[RoomSummary],
        commands: list[HeaterCommand],
    ) -> None:
        command_map = {command.room_id: command for command in commands}
        steps_per_window = max(1, int(60 / self.config.step_seconds))
        for room_index, room_config in enumerate(self.plan.room_configs):
            room_id = room_config.room_id
            signal = next(item for item in signals if item.room_id == room_id)
            summary = next(item for item in summaries if item.room_id == room_id)
            command = command_map[room_id]
            room_state = runtime.room_states[room_id]

            runtime.latest_signals[room_id] = signal
            runtime.latest_summaries[room_id] = summary
            runtime.actual_temps_by_room[room_id].append(signal.temp_c)
            runtime.summaries_by_room[room_id].append(summary)
            runtime.commands_by_room[room_id].append(command)
            runtime.metrics.record_comfort(signal.temp_c, room_config.target_temp_c, signal.occupied)

            energy_kwh = advance_room_state(
                room_config=room_config,
                room_state=room_state,
                outdoor_temp_c=outdoor_temp_c,
                occupied=signal.occupied,
                heater_on=command.heater_on,
                step_seconds=self.config.step_seconds,
                thermal_noise_c=float(self.plan.thermal_noise_c[step, room_index]),
            )
            runtime.metrics.record_energy(energy_kwh)
            room_state.recent_temps.append(signal.temp_c)
            runtime.traces[room_id].append(
                TraceSample(
                    step=step,
                    minute=round(((step + 1) * self.config.step_seconds) / 60.0, 3),
                    actual_temp_c=signal.temp_c,
                    occupied=signal.occupied,
                    heater_on=command.heater_on,
                    temp_state=summary.temp_state,
                    trend=summary.trend,
                )
            )

            if runtime.mode == ControllerMode.FL_BASELINE and runtime.federated is not None:
                runtime.signal_windows[room_id].append(signal.model_copy(update={"heater_on": command.heater_on}))

        if runtime.mode == ControllerMode.FL_BASELINE and runtime.federated is not None:
            should_flush = ((step + 1) % steps_per_window == 0) or (step == self.config.total_steps - 1)
            if should_flush:
                for room_id, window in runtime.signal_windows.items():
                    if not window:
                        continue
                    payload_bytes = runtime.federated.record_window(room_id, window)
                    runtime.metrics.record_payload(payload_bytes)
                    window.clear()
                runtime.metrics.fedavg_rounds = runtime.federated.rounds

    def _actual_by_mode(self) -> dict[str, dict[str, list[float]]]:
        return {
            mode_key: {room_id: list(values) for room_id, values in runtime.actual_temps_by_room.items()}
            for mode_key, runtime in self.mode_runtimes.items()
        }

    def _summaries_by_mode(self) -> dict[str, dict[str, list[RoomSummary]]]:
        return {
            mode_key: {room_id: list(values) for room_id, values in runtime.summaries_by_room.items()}
            for mode_key, runtime in self.mode_runtimes.items()
        }

    def _apply_privacy_results(self, privacy: PrivacyEvaluation) -> None:
        self.privacy_results = privacy.results
        self.heuristic_reconstructions = privacy.heuristic_reconstructions
        self.torch_reconstructions = privacy.torch_reconstructions

    def _elapsed_minutes(self) -> float:
        return round((self.steps_processed * self.config.step_seconds) / 60.0, 4)

    def metrics_snapshot(self) -> RunMetrics:
        elapsed_minutes = max(self._elapsed_minutes(), self.config.step_seconds / 60.0)
        mode_metrics = {
            mode_key: runtime.metrics.as_metrics(
                runtime.mode,
                elapsed_minutes=elapsed_minutes,
                room_count=self.config.room_count,
            )
            for mode_key, runtime in self.mode_runtimes.items()
        }
        comparison: ComparisonStats | None = None
        if mode_metrics:
            comparison = build_comparison(mode_metrics)

        return RunMetrics(
            run_id=self.run_id,
            status=self.status,
            primary_mode=self.config.primary_mode,
            mode_metrics=mode_metrics,
            privacy=self.privacy_results,
            comparison=comparison,
            error=self.error,
        )

    def snapshot(self) -> RunSnapshot:
        runtime = self.mode_runtimes[self.config.primary_mode.value]
        rooms = [
            RoomLiveState(
                room_id=room_config.room_id,
                temp_c=round(runtime.room_states[room_config.room_id].temp_c, 3),
                occupied=runtime.latest_signals.get(room_config.room_id, RawRoomSignal(
                    room_id=room_config.room_id,
                    step=0,
                    temp_c=runtime.room_states[room_config.room_id].temp_c,
                    occupied=runtime.room_states[room_config.room_id].occupied,
                    heater_on=runtime.room_states[room_config.room_id].heater_on,
                    outdoor_temp_c=float(self.plan.outdoor_temps_c[0]),
                )).occupied,
                heater_on=runtime.room_states[room_config.room_id].heater_on,
                temp_state=runtime.latest_summaries.get(room_config.room_id, RoomSummary(
                    room_id=room_config.room_id,
                    step=0,
                    temp_state="ok",
                    occupancy=int(runtime.room_states[room_config.room_id].occupied),
                    trend="steady",
                )).temp_state,
                trend=runtime.latest_summaries.get(room_config.room_id, RoomSummary(
                    room_id=room_config.room_id,
                    step=0,
                    temp_state="ok",
                    occupancy=int(runtime.room_states[room_config.room_id].occupied),
                    trend="steady",
                )).trend,
                target_temp_c=room_config.target_temp_c,
            )
            for room_config in self.plan.room_configs
        ]

        return RunSnapshot(
            run_id=self.run_id,
            status=self.status,
            primary_mode=self.config.primary_mode,
            current_step=self.steps_processed,
            total_steps=self.config.total_steps,
            simulated_minutes=self._elapsed_minutes(),
            rooms=rooms,
            metrics=self.metrics_snapshot(),
            available_modes=list(ControllerMode),
            error=self.error,
        )

    def pause(self) -> RunSnapshot:
        if self.status == RunStatus.RUNNING:
            self.pause_gate.clear()
            self.status = RunStatus.PAUSED
        return self.snapshot()

    def resume(self) -> RunSnapshot:
        if self.status == RunStatus.PAUSED:
            self.pause_gate.set()
            self.status = RunStatus.RUNNING
        return self.snapshot()

    def trace(self, room_id: str, mode: ControllerMode) -> RoomTraceResponse:
        runtime = self.mode_runtimes[mode.value]
        points: list[RoomTracePoint] = []
        heuristic_series = self.heuristic_reconstructions.get(room_id, [])
        torch_series = self.torch_reconstructions.get(room_id, [])

        for index, sample in enumerate(runtime.traces.get(room_id, [])):
            if mode == ControllerMode.AEO_SUMMARY:
                heuristic_value = heuristic_series[index] if index < len(heuristic_series) else None
                torch_value = torch_series[index] if index < len(torch_series) else None
            else:
                heuristic_value = sample.actual_temp_c
                torch_value = sample.actual_temp_c

            points.append(
                RoomTracePoint(
                    step=sample.step,
                    minute=sample.minute,
                    actual_temp_c=sample.actual_temp_c,
                    heuristic_temp_c=heuristic_value,
                    torch_temp_c=torch_value,
                    occupied=sample.occupied,
                    heater_on=sample.heater_on,
                    temp_state=sample.temp_state,
                    trend=sample.trend,
                )
            )

        return RoomTraceResponse(
            run_id=self.run_id,
            room_id=room_id,
            mode=mode,
            points=points,
        )


class RunManager:
    def __init__(self) -> None:
        self._runs: dict[str, ExperimentRun] = {}
        self._latest_run_id: str | None = None

    async def create_run(self, config: RunConfig) -> ExperimentRun:
        run = ExperimentRun(config=config)
        self._runs[run.run_id] = run
        self._latest_run_id = run.run_id
        run.launch()
        return run

    def get(self, run_id: str) -> ExperimentRun | None:
        return self._runs.get(run_id)

    def latest(self) -> ExperimentRun | None:
        if self._latest_run_id is None:
            return None
        return self._runs.get(self._latest_run_id)


run_manager = RunManager()
