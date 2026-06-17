from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.agents.policy import RoomPolicyAgent
from app.models import CoolingCommand, RoomSummary


class OrchestratorState(TypedDict, total=False):
    step: int
    summaries: list[RoomSummary]
    previous_commands: dict[str, bool]
    building_context: dict[str, int]
    commands: list[CoolingCommand]


class AEOOrchestratorGraph:
    """
    Two-node LangGraph orchestrator for cooling control.

    Node 1 — aggregate_context: count occupied/hot/cold rooms across the building.
    Node 2 — decide_commands:   apply a cooling budget, prioritise occupied-hot rooms.

    The orchestrator operates on AEO summaries only (never raw sensor data),
    making data minimisation a first-class runtime objective.
    """

    def __init__(self, target_temp_c: float) -> None:
        self.policy = RoomPolicyAgent(target_temp_c=target_temp_c)
        builder = StateGraph(OrchestratorState)
        builder.add_node("aggregate_context", self._aggregate_context)
        builder.add_node("decide_commands", self._decide_commands)
        builder.set_entry_point("aggregate_context")
        builder.add_edge("aggregate_context", "decide_commands")
        builder.add_edge("decide_commands", END)
        self.graph = builder.compile()

    def _aggregate_context(self, state: OrchestratorState) -> OrchestratorState:
        summaries = state["summaries"]
        context = {
            "occupied_count": sum(s.occupancy for s in summaries),
            "hot_count": sum(s.temp_state == "hot" for s in summaries),
            "cold_count": sum(s.temp_state == "cold" for s in summaries),
            "room_count": len(summaries),
        }
        return {"building_context": context}

    def _decide_commands(self, state: OrchestratorState) -> OrchestratorState:
        summaries = state["summaries"]
        previous = state["previous_commands"]
        context = state["building_context"]
        desired: list[tuple[float, CoolingCommand]] = []
        keep_off: list[CoolingCommand] = []

        for summary in summaries:
            decision = self.policy.decide_from_summary(
                summary,
                previous_cooler_on=previous.get(summary.room_id, False),
            )
            command = self.policy.as_command(summary.room_id, summary.step, decision)
            if decision.cooler_on:
                desired.append((decision.priority, command))
            else:
                keep_off.append(command)

        # Budget: prioritise occupied-hot rooms; cap to avoid overloading the system
        budget = min(
            context["room_count"],
            max(2, context["occupied_count"] + max(1, context["hot_count"] // 2)),
        )
        desired.sort(key=lambda item: item[0], reverse=True)
        approved_ids = {cmd.room_id for _, cmd in desired[:budget]}

        commands: list[CoolingCommand] = []
        for _, cmd in desired:
            active = cmd.room_id in approved_ids
            commands.append(
                CoolingCommand(
                    room_id=cmd.room_id,
                    step=cmd.step,
                    cooler_on=active,
                    reason=cmd.reason if active else "budget_limited",
                )
            )
        commands.extend(keep_off)
        commands.sort(key=lambda c: c.room_id)
        return {"commands": commands}

    def run_step(
        self,
        step: int,
        summaries: list[RoomSummary],
        previous_commands: dict[str, bool],
    ) -> tuple[list[CoolingCommand], float]:
        """Returns (commands, latency_ms)."""
        t0 = time.perf_counter()
        result = self.graph.invoke(
            {
                "step": step,
                "summaries": summaries,
                "previous_commands": previous_commands,
            }
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return result["commands"], latency_ms
