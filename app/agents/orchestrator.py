from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.agents.policy import RoomPolicyAgent
from app.models import HeaterCommand, RoomSummary


class OrchestratorState(TypedDict, total=False):
    step: int
    summaries: list[RoomSummary]
    previous_commands: dict[str, bool]
    building_context: dict[str, int]
    commands: list[HeaterCommand]


class AEOOrchestratorGraph:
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
            "occupied_count": sum(summary.occupancy for summary in summaries),
            "cold_count": sum(summary.temp_state == "cold" for summary in summaries),
            "hot_count": sum(summary.temp_state == "hot" for summary in summaries),
            "room_count": len(summaries),
        }
        return {"building_context": context}

    def _decide_commands(self, state: OrchestratorState) -> OrchestratorState:
        summaries = state["summaries"]
        previous = state["previous_commands"]
        context = state["building_context"]
        desired: list[tuple[float, HeaterCommand]] = []
        keep_off: list[HeaterCommand] = []

        for summary in summaries:
            decision = self.policy.decide_from_summary(
                summary,
                previous_heater_on=previous.get(summary.room_id, False),
            )
            command = self.policy.as_command(summary.room_id, summary.step, decision)
            if decision.heater_on:
                desired.append((decision.priority, command))
            else:
                keep_off.append(command)

        budget = min(
            context["room_count"],
            max(2, context["occupied_count"] + max(1, context["cold_count"] // 2)),
        )
        desired.sort(key=lambda item: item[0], reverse=True)
        approved_ids = {command.room_id for _, command in desired[:budget]}

        commands: list[HeaterCommand] = []
        for _, command in desired:
            heater_on = command.room_id in approved_ids
            commands.append(
                HeaterCommand(
                    room_id=command.room_id,
                    step=command.step,
                    heater_on=heater_on,
                    reason=command.reason if heater_on else "budget_limited",
                )
            )
        commands.extend(keep_off)
        commands.sort(key=lambda item: item.room_id)
        return {"commands": commands}

    def run_step(
        self,
        step: int,
        summaries: list[RoomSummary],
        previous_commands: dict[str, bool],
    ) -> list[HeaterCommand]:
        result = self.graph.invoke(
            {
                "step": step,
                "summaries": summaries,
                "previous_commands": previous_commands,
            }
        )
        return result["commands"]
