"""Aerial scout agent."""

from __future__ import annotations

from .base import AgentType, BaseAgent


class AerialScout(BaseAgent):
    """
    Aerial scouts fly over all terrain at uniform cost, providing rapid
    frontier discovery.  They cannot perform close-range scientific analysis.
    Energy consumption is higher to model rotorcraft power demands (cf. Ingenuity).
    """

    @property
    def agent_type(self) -> AgentType:
        return AgentType.SCOUT

    def can_enter(self, cell: object) -> bool:
        # Scouts fly over the terrain rather than through it.
        return True  # type: ignore[return-value]

    def _move_energy_cost(self, terrain_cost: float) -> float:
        # Scouts use a fixed movement cost.
        return self.energy_per_step  # terrain_cost is deliberately ignored
