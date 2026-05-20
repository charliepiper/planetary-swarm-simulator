"""Relay agent used to keep the swarm connected by acting as an adaptive communication bridge"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import Action, AgentType, BaseAgent

if TYPE_CHECKING:
    from ..terrain.map import TerrainMap


class RelayNode(BaseAgent):
    """Mobile communication node.

    Relay nodes are dumb communication infrastructure.  Their only job is to
    fill gaps in the swarm's communication graph; they cannot perform science
    collection or active scanning.  Movement (to reposition toward comm gaps)
    is supported but strip any scan/analyse intent passed down by a policy.
    """

    @property
    def agent_type(self) -> AgentType:
        return AgentType.RELAY

    def can_enter(self, cell: object) -> bool:
        return cell.passable_ground  # type: ignore[union-attr]

    def _move_energy_cost(self, terrain_cost: float) -> float:
        return self.energy_per_step * terrain_cost

    def step(
        self,
        action: Action,
        terrain_map: "TerrainMap",
        current_step: int,
        solar_mult: float = 0.0,
    ) -> None:
        # Ignore scan/analyse flags even if a policy passes them through.
        action.do_scan = False
        action.do_analyze = False
        super().step(action, terrain_map, current_step, solar_mult)
