from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from app.agents.federated import FederatedCoordinator
from app.agents.orchestrator import AEOOrchestratorGraph
from app.agents.policy import RLPolicyAgent, RoomPolicyAgent
from app.agents.summarizer import ZoneSummarizerAgent
from app.eval.metrics import ModeAccumulator, build_comparison, serialized_size_bytes
from app.eval.privacy import PrivacyEvaluation, evaluate_privacy
from app.models import (
    ComparisonStats,
    ControllerMode,
    CoolingCommand,
    DataSource,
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
    cooler_on: bool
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
    commands_by_room: dict[str, list[CoolingCommand]] = field(default_factory=lambda: defaultdict(list))
    signal_windows: dict[str, list[RawRoomSignal]] = field(default_factory=lambda: defaultdict(list))
    federated: FederatedCoordinator | None = None
    # AoI: tracks when each room last sent an update
    last_sent_step: dict[str, int] = field(default_factory=dict)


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
        self.rl_agent = RLPolicyAgent()
        self.mode_runtimes = self._build_mode_runtimes()
        self.privacy_results: dict[str, PrivacyResult] = {
            mode.value: PrivacyResult(mode=mode, note="Pending run completion")
            for mode in ControllerMode
        }
        self.heuristic_reconstructions: dict[str, list[float]] = {}
        self.torch_reconstructions: dict[str, list[float]] = {}
        self.steps_processed = 0
        self.pause_gate = asyncio.Event()
        self.pause_gate.set()
        self.task: asyncio.Task[None] | None = None

    def _available_modes(self) -> list[ControllerMode]:
        modes = [
            ControllerMode.RAW_CENTRAL,
            ControllerMode.AEO_SUMMARY,
            ControllerMode.FL_BASELINE,
        ]
        if self.rl_agent.is_loaded:
            modes.append(ControllerMode.RL_SUMMARY)
        return modes

    def _build_mode_runtimes(self) -> dict[str, ModeRuntime]:
        runtimes: dict[str, ModeRuntime] = {}
        initial_occupancy = self.plan.occupancy[0]
        modes = self._available_modes()
        for mode in modes:
            room_states = {
                rc.room_id: initialize_runtime_state(rc, bool(initial_occupancy[idx]))
                for idx, rc in enumerate(self.plan.room_configs)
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
                for mode_runtime in self.mode_runtimes.values():
                    signals, summaries = self._collect_observations(mode_runtime, step, outdoor_temp_c)
                    self._record_communication(mode_runtime, signals, summaries, step)
                    commands, latency_ms = self._decide_commands(
                        mode_runtime.mode, step, signals, summaries, mode_runtime
                    )
                    if latency_ms > 0:
                        mode_runtime.metrics.record_latency(latency_ms)
                    self._apply_step(mode_runtime, step, outdoor_temp_c, signals, summaries, commands)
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
        except Exception as exc:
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
        for room_index, rc in enumerate(self.plan.room_configs):
            room_state = runtime.room_states[rc.room_id]
            occupied = bool(self.plan.occupancy[step, room_index])
            signal = RawRoomSignal(
                room_id=rc.room_id,
                step=step,
                temp_c=round(room_state.temp_c, 4),
                occupied=occupied,
                cooler_on=room_state.cooler_on,
                outdoor_temp_c=round(outdoor_temp_c, 4),
            )
            summary = self.summarizer.summarize(signal, rc.target_temp_c, room_state.recent_temps)
            signals.append(signal)
            summaries.append(summary)
        return signals, summaries

    def _record_communication(
        self,
        runtime: ModeRuntime,
        signals: list[RawRoomSignal],
        summaries: list[RoomSummary],
        step: int,
    ) -> None:
        if runtime.mode == ControllerMode.RAW_CENTRAL:
            for signal in signals:
                runtime.metrics.record_payload(serialized_size_bytes(signal))
                # AoI for raw: always current
                runtime.metrics.record_aoi(0.0)
                runtime.last_sent_step[signal.room_id] = step

        elif runtime.mode in (ControllerMode.AEO_SUMMARY, ControllerMode.RL_SUMMARY):
            for i, summary in enumerate(summaries):
                prev_summary = runtime.latest_summaries.get(summary.room_id)
                # Adaptive sending: only send when state has changed
                state_changed = (
                    prev_summary is None
                    or prev_summary.temp_state != summary.temp_state
                    or prev_summary.trend != summary.trend
                    or prev_summary.occupancy != summary.occupancy
                )
                if state_changed or step == 0:
                    runtime.metrics.record_payload(serialized_size_bytes(summary))
                    last = runtime.last_sent_step.get(summary.room_id, step)
                    runtime.metrics.record_aoi(float(step - last))
                    runtime.last_sent_step[summary.room_id] = step
                # Always record AoI (staleness since last send)
                else:
                    last = runtime.last_sent_step.get(summary.room_id, step)
                    runtime.metrics.record_aoi(float(step - last))

    def _decide_commands(
        self,
        mode: ControllerMode,
        step: int,
        signals: list[RawRoomSignal],
        summaries: list[RoomSummary],
        runtime: ModeRuntime,
    ) -> tuple[list[CoolingCommand], float]:
        latency_ms = 0.0

        if mode == ControllerMode.AEO_SUMMARY:
            previous = {
                sig.room_id: runtime.room_states[sig.room_id].cooler_on
                for sig in signals
            }
            commands, latency_ms = self.orchestrator.run_step(
                step=step, summaries=summaries, previous_commands=previous
            )
            return commands, latency_ms

        if mode == ControllerMode.RL_SUMMARY:
            t0 = time.perf_counter()
            commands: list[CoolingCommand] = []
            for summary in summaries:
                decision = self.rl_agent.decide(summary)
                commands.append(self.rl_agent.as_command(summary.room_id, step, decision))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return commands, latency_ms

        if mode == ControllerMode.FL_BASELINE:
            commands = []
            for signal in signals:
                previous = runtime.room_states[signal.room_id].cooler_on
                decision = self.room_policy.decide_from_raw(signal, previous_cooler_on=previous)
                commands.append(self.room_policy.as_command(signal.room_id, step, decision))
            return commands, 0.0

        # RAW_CENTRAL: rule-based with building-level budget
        desired: list[tuple[float, CoolingCommand]] = []
        keep_off: list[CoolingCommand] = []
        for signal in signals:
            previous = runtime.room_states[signal.room_id].cooler_on
            decision = self.room_policy.decide_from_raw(signal, previous_cooler_on=previous)
            command = self.room_policy.as_command(signal.room_id, step, decision)
            if decision.cooler_on:
                desired.append((decision.priority, command))
            else:
                keep_off.append(command)

        occupied_count = sum(sig.occupied for sig in signals)
        heating_candidates = len(desired)
        budget = min(len(signals), max(2, occupied_count + max(1, heating_candidates // 2)))
        desired.sort(key=lambda item: item[0], reverse=True)
        approved_ids = {cmd.room_id for _, cmd in desired[:budget]}
        commands = [
            CoolingCommand(
                room_id=cmd.room_id,
                step=cmd.step,
                cooler_on=cmd.room_id in approved_ids,
                reason=cmd.reason if cmd.room_id in approved_ids else "budget_limited",
            )
            for _, cmd in desired
        ]
        commands.extend(keep_off)
        commands.sort(key=lambda c: c.room_id)
        return commands, 0.0

    def _apply_step(
        self,
        runtime: ModeRuntime,
        step: int,
        outdoor_temp_c: float,
        signals: list[RawRoomSignal],
        summaries: list[RoomSummary],
        commands: list[CoolingCommand],
    ) -> None:
        command_map = {cmd.room_id: cmd for cmd in commands}
        steps_per_window = max(1, int(60 / self.config.step_seconds))
        for room_index, rc in enumerate(self.plan.room_configs):
            room_id = rc.room_id
            signal = next(s for s in signals if s.room_id == room_id)
            summary = next(s for s in summaries if s.room_id == room_id)
            command = command_map[room_id]
            room_state = runtime.room_states[room_id]

            runtime.latest_signals[room_id] = signal
            runtime.latest_summaries[room_id] = summary
            runtime.actual_temps_by_room[room_id].append(signal.temp_c)
            runtime.summaries_by_room[room_id].append(summary)
            runtime.commands_by_room[room_id].append(command)
            runtime.metrics.record_comfort(signal.temp_c, rc.target_temp_c, signal.occupied)

            energy_kwh = advance_room_state(
                room_config=rc,
                room_state=room_state,
                outdoor_temp_c=outdoor_temp_c,
                occupied=signal.occupied,
                cooler_on=command.cooler_on,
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
                    cooler_on=command.cooler_on,
                    temp_state=summary.temp_state,
                    trend=summary.trend,
                )
            )

            if runtime.mode == ControllerMode.FL_BASELINE and runtime.federated is not None:
                runtime.signal_windows[room_id].append(
                    signal.model_copy(update={"cooler_on": command.cooler_on})
                )

        if runtime.mode == ControllerMode.FL_BASELINE and runtime.federated is not None:
            should_flush = (
                ((step + 1) % steps_per_window == 0) or (step == self.config.total_steps - 1)
            )
            if should_flush:
                for room_id, window in runtime.signal_windows.items():
                    if not window:
                        continue
                    payload_bytes = runtime.federated.record_window(room_id, window)
                    runtime.metrics.record_payload(payload_bytes)
                    last = runtime.last_sent_step.get(room_id, step)
                    runtime.metrics.record_aoi(float(step - last))
                    runtime.last_sent_step[room_id] = step
                    window.clear()
                runtime.metrics.fedavg_rounds = runtime.federated.rounds

    def _actual_by_mode(self) -> dict[str, dict[str, list[float]]]:
        return {
            mk: {rid: list(vals) for rid, vals in mr.actual_temps_by_room.items()}
            for mk, mr in self.mode_runtimes.items()
        }

    def _summaries_by_mode(self) -> dict[str, dict[str, list[RoomSummary]]]:
        return {
            mk: {rid: list(vals) for rid, vals in mr.summaries_by_room.items()}
            for mk, mr in self.mode_runtimes.items()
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
            mk: mr.metrics.as_metrics(mr.mode, elapsed_minutes=elapsed_minutes, room_count=self.config.room_count)
            for mk, mr in self.mode_runtimes.items()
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
        primary_mode = self.config.primary_mode
        # Fall back to AEO_SUMMARY if RL not loaded
        if primary_mode == ControllerMode.RL_SUMMARY and primary_mode.value not in self.mode_runtimes:
            primary_mode = ControllerMode.AEO_SUMMARY
        runtime = self.mode_runtimes.get(primary_mode.value, list(self.mode_runtimes.values())[0])
        rooms = []
        for rc in self.plan.room_configs:
            rs = runtime.room_states[rc.room_id]
            sig = runtime.latest_signals.get(rc.room_id)
            summ = runtime.latest_summaries.get(rc.room_id)
            rooms.append(
                RoomLiveState(
                    room_id=rc.room_id,
                    temp_c=round(rs.temp_c, 3),
                    occupied=sig.occupied if sig else rs.occupied,
                    cooler_on=rs.cooler_on,
                    temp_state=summ.temp_state if summ else "ok",
                    trend=summ.trend if summ else "steady",
                    target_temp_c=rc.target_temp_c,
                )
            )
        return RunSnapshot(
            run_id=self.run_id,
            status=self.status,
            primary_mode=primary_mode,
            current_step=self.steps_processed,
            total_steps=self.config.total_steps,
            simulated_minutes=self._elapsed_minutes(),
            rooms=rooms,
            metrics=self.metrics_snapshot(),
            available_modes=self._available_modes(),
            rl_model_loaded=self.rl_agent.is_loaded,
            data_source=self.config.data_source,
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
        if mode.value not in self.mode_runtimes:
            mode = ControllerMode.AEO_SUMMARY
        runtime = self.mode_runtimes[mode.value]
        points: list[RoomTracePoint] = []
        heuristic_series = self.heuristic_reconstructions.get(room_id, [])
        torch_series = self.torch_reconstructions.get(room_id, [])
        for index, sample in enumerate(runtime.traces.get(room_id, [])):
            if mode in (ControllerMode.AEO_SUMMARY, ControllerMode.RL_SUMMARY):
                h_val = heuristic_series[index] if index < len(heuristic_series) else None
                t_val = torch_series[index] if index < len(torch_series) else None
            else:
                h_val = sample.actual_temp_c
                t_val = sample.actual_temp_c
            points.append(
                RoomTracePoint(
                    step=sample.step,
                    minute=sample.minute,
                    actual_temp_c=sample.actual_temp_c,
                    heuristic_temp_c=h_val,
                    torch_temp_c=t_val,
                    occupied=sample.occupied,
                    cooler_on=sample.cooler_on,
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
