"""Ground rover agent, primary exploration and science agent"""

from __future__ import annotations

from .base import AgentType, BaseAgent


class GroundRover(BaseAgent):
    """
    Ground rovers traverse the surface at moderate speed, carry scientific
    instruments, and are the only agents capable of close-range analysis.
    They cannot enter impassable cells (cliffs, crevasses).
    """

    @property
    def agent_type(self) -> AgentType:
        return AgentType.ROVER

    def can_enter(self, cell: object) -> bool:
        return cell.passable_ground  # type: ignore[union-attr]

    def _move_energy_cost(self, terrain_cost: float) -> float:
        # Rovers pay the full terrain traversal cost.
        return self.energy_per_step * terrain_cost
