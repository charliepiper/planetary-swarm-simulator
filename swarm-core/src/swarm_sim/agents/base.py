r"""
Layer 2 — Agent Model Base Classes

Defines the shared interface all agent types implement.

An agent exposes:
  - state   : position, energy, status, role
  - act()   : consume energy, move, mark cells explored
  - sense() : update explored cells within sensing radius
  - step()  : called once per simulation timestep
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..terrain.map import TerrainMap
    from .belief import BeliefMap, Observation


class AgentType(IntEnum):
    ROVER = 0
    SCOUT = 1
    RELAY = 2


class AgentStatus(IntEnum):
    ACTIVE = 0  # operating normally
    INACTIVE = 1  # energy depleted, will recharge
    FAILED = 2  # permanently removed


class MessageType(IntEnum):
    FRONTIER_REPORT = 0  # agent shares discovered frontier coordinates
    TASK_CLAIM = 1  # agent claims a frontier (market / adaptive)
    TASK_RELEASE = 2  # agent releases a claimed frontier
    PHEROMONE_UPDATE = 3  # ACO pheromone broadcast
    RECRUITMENT = 4  # Bee-inspired waggle-dance equivalent
    HEARTBEAT = 5  # keep-alive for failure detection
    RELAY_FORWARD = 6  # message being forwarded by a relay node
    OBSERVATION = 7  # raw cell observations for belief merging


@dataclass
class Message:
    sender_id: int
    msg_type: MessageType
    payload: dict[str, Any]
    receiver_id: int | None = None
    hop_count: int = 0
    timestamp: int = 0


class Action:
    """Lightweight value type for the next action an agent will execute."""

    __slots__ = ("dx", "dy", "do_scan", "do_analyze")

    def __init__(
        self,
        dx: int = 0,
        dy: int = 0,
        do_scan: bool = False,
        do_analyze: bool = False,
    ) -> None:
        self.dx = dx
        self.dy = dy
        self.do_scan = do_scan
        self.do_analyze = do_analyze

    @classmethod
    def wait(cls) -> "Action":
        return cls()

    @classmethod
    def move(cls, dx: int, dy: int) -> "Action":
        return cls(dx=dx, dy=dy)

    def is_move(self) -> bool:
        return self.dx != 0 or self.dy != 0

    def __repr__(self) -> str:
        if self.do_analyze:
            return "Action(analyze)"
        if self.do_scan:
            return "Action(scan)"
        if self.is_move():
            return f"Action(move {self.dx:+d},{self.dy:+d})"
        return "Action(wait)"


class BaseAgent:
    """Base class used by all agent types."""

    def __init__(
        self,
        agent_id: int,
        x: int,
        y: int,
        sensing_radius: int,
        comm_radius: int,
        energy_budget: float,
        energy_per_step: float,
        recharge_steps: int = 50,
        passive_recharge_rate: float = 0.0,
        solar_recharge_rate: float = 0.0,
        speed: int = 1,
    ) -> None:
        self.id = agent_id
        self.x = x
        self.y = y

        self.sensing_radius = sensing_radius
        self.comm_radius = comm_radius
        self.speed = speed

        self.energy = energy_budget
        self.energy_budget = energy_budget
        self.energy_per_step = energy_per_step

        # baseline recharge is always available; solar is added during daytime.
        self.passive_recharge_rate = passive_recharge_rate
        self.solar_recharge_rate = solar_recharge_rate

        self.status = AgentStatus.ACTIVE
        self._inactive_since: int = -1
        self._recharge_steps = recharge_steps
        self._current_step: int = 0

        # run statistics
        self.total_distance: float = 0.0
        self.cells_explored: int = 0
        self.science_collected: float = 0.0
        self.messages_sent: int = 0
        self.messages_received: int = 0

        # CommNetwork drains the outbox and fills the inbox each step.
        self._outbox: list[Message] = []
        self._inbox: list[Message] = []

        # attatched by the factory once the terrain dimensions are known.
        self.belief: "BeliefMap | None" = None
        self._pending_observations: list["Observation"] = []

    # Subclass interface
    @property
    def agent_type(self) -> AgentType:
        raise NotImplementedError

    def can_enter(self, cell: Any) -> bool:  # cell: terrain.Cell
        raise NotImplementedError

    def _move_energy_cost(self, terrain_cost: float) -> float:
        """Energy consumed to move one cell with terrain cost multiplier."""
        return self.energy_per_step * terrain_cost

    # Core per-step logic
    def step(
        self,
        action: Action,
        terrain_map: "TerrainMap",
        current_step: int,
        solar_mult: float = 0.0,
    ) -> None:
        """Execute one timestep for this agent."""
        if self.status == AgentStatus.FAILED:
            return

        self._current_step = current_step

        recharge = self.passive_recharge_rate + solar_mult * self.solar_recharge_rate
        if recharge > 0:
            self.energy = min(self.energy_budget, self.energy + recharge)

        if self.status == AgentStatus.INACTIVE:
            if self.energy > 0:
                self.status = AgentStatus.ACTIVE
            else:
                self._try_recharge(current_step)
            return

        if action.is_move():
            self._execute_move(action.dx, action.dy, terrain_map)
        if action.do_scan:
            self._execute_scan(terrain_map)
        if action.do_analyze:
            self._execute_analyze(terrain_map)

        # every active agent still senses passively after acting.
        self.sense(terrain_map)

        # Idle energy drain
        self.energy -= self.energy_per_step * 0.1
        self._check_energy(current_step)

    def sub_step_move(self, dx: int, dy: int, terrain_map: "TerrainMap") -> None:
        """Execute an extra movement sub-step for fast agents (speed > 1).

        Unlike ``step()``, this does NOT apply recharge, idle drain, or
        status checks - only the movement cost and passive sensing.  This
        prevents energy being double-counted when the simulator replays a
        move action for each speed point above 1.
        """
        if self.status != AgentStatus.ACTIVE:
            return
        self._execute_move(dx, dy, terrain_map)
        self.sense(terrain_map)

    def sense(self, terrain_map: "TerrainMap") -> None:
        """Mark cells within sensing radius as explored, and fold the
        observations into this agent's belief map."""
        r = self.sensing_radius
        step = self._current_step
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = self.x + dx, self.y + dy
                if terrain_map.in_bounds(nx, ny):
                    cell = terrain_map.cell_at(nx, ny)
                    if not cell.explored:
                        cell.explored = True
                        self.cells_explored += 1
                    if self.belief is not None:
                        change = self.belief.observe_cell(cell, step)
                        if change is not None:
                            self._pending_observations.append(change)

    def attach_belief(self, terrain_map: "TerrainMap") -> None:
        """Give the agent a fresh BeliefMap sized to the terrain. Called by
        the factory after construction."""
        from .belief import BeliefMap

        self.belief = BeliefMap(terrain_map.width, terrain_map.height)
        self._pending_observations = []

    def emit_observations(self, step: int) -> None:
        """Broadcast observations gathered since the last emit. Receivers
        that share the belief substrate will merge them into their own
        belief maps."""
        if not self._pending_observations:
            return
        payload = [
            (o.x, o.y, o.has_science, o.science_value, o.step) for o in self._pending_observations
        ]
        self.send(
            Message(
                sender_id=self.id,
                msg_type=MessageType.OBSERVATION,
                payload={"observations": payload},
                timestamp=step,
            )
        )
        self._pending_observations.clear()

    def merge_inbox_observations(self) -> None:
        """Fold any OBSERVATION messages in the inbox into the belief map.
        Non-observation messages are left in the inbox for the policy."""
        if self.belief is None:
            return
        from .belief import Observation

        kept: list[Message] = []
        for msg in self._inbox:
            if msg.msg_type == MessageType.OBSERVATION:
                for x, y, has_sci, val, step in msg.payload.get("observations", []):
                    self.belief.merge(
                        Observation(
                            x=x,
                            y=y,
                            has_science=has_sci,
                            science_value=val,
                            step=step,
                        )
                    )
            elif (
                msg.msg_type == MessageType.RELAY_FORWARD
                and msg.payload.get("original_type") == MessageType.OBSERVATION
            ):
                for x, y, has_sci, val, step in msg.payload.get("observations", []):
                    self.belief.merge(
                        Observation(
                            x=x,
                            y=y,
                            has_science=has_sci,
                            science_value=val,
                            step=step,
                        )
                    )
            else:
                kept.append(msg)
        self._inbox = kept

    def send(self, msg: Message) -> None:
        self._outbox.append(msg)
        self.messages_sent += 1

    def receive(self, msg: Message) -> None:
        self._inbox.append(msg)
        self.messages_received += 1

    def drain_outbox(self) -> list[Message]:
        msgs = list(self._outbox)
        self._outbox.clear()
        return msgs

    def drain_inbox(self) -> list[Message]:
        msgs = list(self._inbox)
        self._inbox.clear()
        return msgs

    def mark_failed(self) -> None:
        self.status = AgentStatus.FAILED

    def reset(self, x: int, y: int) -> None:
        """Reset agent to initial state for a new run."""
        self.x = x
        self.y = y
        self.energy = self.energy_budget
        self.status = AgentStatus.ACTIVE
        self._inactive_since = -1
        self.total_distance = 0.0
        self.cells_explored = 0
        self.science_collected = 0.0
        self.messages_sent = 0
        self.messages_received = 0
        self._outbox.clear()
        self._inbox.clear()
        self._pending_observations = []
        if self.belief is not None:
            self.belief.reset()
        self._current_step = 0

    # Private helpers
    def _execute_move(self, dx: int, dy: int, terrain_map: "TerrainMap") -> None:
        nx, ny = self.x + dx, self.y + dy
        if not terrain_map.in_bounds(nx, ny):
            return
        dst_cell = terrain_map.cell_at(nx, ny)
        if not self.can_enter(dst_cell):
            return
        cost = self._move_energy_cost(dst_cell.traversal_cost)
        if self.energy < cost:
            return
        self.energy -= cost
        self.x, self.y = nx, ny
        self.total_distance += 1.0
        if self.id not in dst_cell.visited_by:
            dst_cell.visited_by.append(self.id)

    def _execute_scan(self, terrain_map: "TerrainMap") -> None:
        """Extended scan action (primarily for scouts - wider sensing burst)."""
        r = self.sensing_radius * 2
        step = self._current_step
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = self.x + dx, self.y + dy
                if terrain_map.in_bounds(nx, ny):
                    cell = terrain_map.cell_at(nx, ny)
                    if not cell.explored:
                        cell.explored = True
                        self.cells_explored += 1
                    # Scouts flag any science targets they sense - value preserved.
                    if (
                        self.agent_type == AgentType.SCOUT
                        and cell.has_science_target
                        and cell.science_value > 0
                        and not cell.science_discovered
                    ):
                        cell.science_discovered = True
                        cell.science_discovered_by = self.id
                    if self.belief is not None:
                        change = self.belief.observe_cell(cell, step)
                        if change is not None:
                            self._pending_observations.append(change)
        cost = self.energy_per_step * 1.5
        self.energy -= cost

    def _execute_analyze(self, terrain_map: "TerrainMap") -> None:
        """Close-range scientific analysis at current cell.

        Role split: only ground rovers physically collect science (the target
        value is captured and zeroed). Aerial scouts cannot perform the close
        contact analysis, they only flag the target as discovered so a rover
        can be dispatched. Relays do nothing here of course.
        """
        cell = terrain_map.cell_at(self.x, self.y)
        if not (cell.has_science_target and cell.science_value > 0):
            return
        if self.agent_type == AgentType.ROVER:
            self.science_collected += cell.science_value
            cell.science_value = 0.0  # consumed - value already captured
            cell.science_discovered = True
            if cell.science_discovered_by is None:
                cell.science_discovered_by = self.id
            if self.belief is not None:
                self._pending_observations.append(
                    self.belief.mark_collected(self.x, self.y, self._current_step)
                )
        elif self.agent_type == AgentType.SCOUT:
            # Flag only - value remains for a rover to collect later.
            if not cell.science_discovered:
                cell.science_discovered = True
                cell.science_discovered_by = self.id

    def _check_energy(self, current_step: int) -> None:
        if self.energy <= 0 and self.status == AgentStatus.ACTIVE:
            self.energy = 0
            self.status = AgentStatus.INACTIVE
            self._inactive_since = current_step

    def _try_recharge(self, current_step: int) -> None:
        if current_step - self._inactive_since >= self._recharge_steps:
            self.energy = self.energy_budget * 0.5  # partial recharge
            self.status = AgentStatus.ACTIVE

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(id={self.id}, "
            f"pos=({self.x},{self.y}), "
            f"energy={self.energy:.1f}/{self.energy_budget}, "
            f"status={self.status.name})"
        )
