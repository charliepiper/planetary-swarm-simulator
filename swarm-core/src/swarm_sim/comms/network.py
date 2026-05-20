r"""
Layer 3 — Communication Network

Models peer-to-peer radio communication with:
    - Euclidean range limits per agent type
    - Terrain occlusion (Bresenham line-of-sight sampling)
    - Relay node store-and-forward message buffering
    - Per-step cumulative message counting for the Comm Overhead KPI

Upward interface: neighbour_list(agent) -> [agent], route_messages()
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np

from ..agents.base import AgentStatus, AgentType, Message, MessageType
from ..terrain.classes import CommOcclusion

if TYPE_CHECKING:
    from ..agents.base import BaseAgent
    from ..terrain.map import TerrainMap


# Terrain occlusion reduces effective radio range.
_OCCLUSION_RANGE_SCALE: dict[CommOcclusion, float] = {
    CommOcclusion.NONE: 1.00,
    CommOcclusion.MINOR: 0.90,
    CommOcclusion.SIGNIFICANT: 0.65,
    CommOcclusion.SEVERE: 0.35,
    CommOcclusion.TOTAL: 0.00,
}


class CommNetwork:
    """Maintains neighbours, direct messages, and relay buffering."""

    def __init__(
        self,
        agents: list["BaseAgent"],
        terrain_map: "TerrainMap",
        buffer_size: int = 50,
        relay_ttl: int = 5,
    ) -> None:
        self._agents = agents
        self._agent_map: dict[int, "BaseAgent"] = {a.id: a for a in agents}
        self._terrain = terrain_map
        self._buffer_size = buffer_size
        self._relay_ttl = relay_ttl

        # relay node message buffers.
        self._relay_buffers: dict[int, list[Message]] = defaultdict(list)

        self.total_messages: int = 0
        self._step_messages: int = 0

        # rebuilt each step.
        self._neighbours: dict[int, list["BaseAgent"]] = {}

    # Per-step API called by the engine
    def update(self, current_step: int) -> None:
        """
        Full communication update for one timestep:
          1. Rebuild neighbour lists
          2. Drain agent outboxes and route direct messages
          3. Process relay buffers (store-and-forward)
        """
        self._step_messages = 0
        self._rebuild_neighbours()
        self._route_direct_messages(current_step)
        self._process_relay_buffers(current_step)
        self.total_messages += self._step_messages

    def neighbours_of(self, agent: "BaseAgent") -> list["BaseAgent"]:
        """Return the cached neighbour list for an agent."""
        return self._neighbours.get(agent.id, [])

    def reset(self) -> None:
        """Clear state between simulation runs."""
        self.total_messages = 0
        self._step_messages = 0
        self._neighbours.clear()
        self._relay_buffers.clear()

    # Neighbour discovery
    def _rebuild_neighbours(self) -> None:
        """
        For each active agent, find every other active agent within comm
        range, adjusted for terrain occlusion.
        """
        active = [a for a in self._agents if a.status == AgentStatus.ACTIVE]
        self._neighbours = {a.id: [] for a in active}

        for i, a in enumerate(active):
            for j in range(i + 1, len(active)):
                b = active[j]
                if self._can_communicate(a, b):
                    self._neighbours[a.id].append(b)
                    self._neighbours[b.id].append(a)

    def _can_communicate(self, a: "BaseAgent", b: "BaseAgent") -> bool:
        """True if a and b are within effective comm range of each other."""
        dx = a.x - b.x
        dy = a.y - b.y
        dist = np.sqrt(dx * dx + dy * dy)

        # effective range is the minimum of both agents' radii
        raw_range = min(a.comm_radius, b.comm_radius)

        occlusion = self._terrain.comm_occlusion_between(a.x, a.y, b.x, b.y)
        scale = _OCCLUSION_RANGE_SCALE[occlusion]

        # relay nodes get a boost - elevated antennas have better LoS
        if a.agent_type == AgentType.RELAY or b.agent_type == AgentType.RELAY:
            scale = min(1.0, scale + 0.20)

        effective_range = raw_range * scale
        return dist <= effective_range

    # direct message routing
    def _route_direct_messages(self, step: int) -> None:
        """Drain each agent's outbox and deliver reachable messages."""
        for agent in self._agents:
            if agent.status == AgentStatus.FAILED:
                continue
            msgs = agent.drain_outbox()
            neighbours = self._neighbours.get(agent.id, [])
            neighbour_ids = {n.id for n in neighbours}

            for msg in msgs:
                if msg.receiver_id is None:
                    # broadcast to all reachable neighbours
                    for nb in neighbours:
                        nb.receive(msg)
                        self._step_messages += 1
                elif msg.receiver_id in neighbour_ids:
                    # Unicast - direct delivery
                    self._agent_map[msg.receiver_id].receive(msg)
                    self._step_messages += 1
                else:
                    # Not directly reachable - try relay buffering
                    self._buffer_for_relay(msg, agent, step)

    # Relay store-and-forward
    def _buffer_for_relay(self, msg: Message, sender: "BaseAgent", step: int) -> None:
        """Find the best relay for the message and buffer it there."""
        if msg.hop_count >= self._relay_ttl:
            return

        relay_agents = [
            a for a in self._neighbours.get(sender.id, []) if a.agent_type == AgentType.RELAY
        ]
        if not relay_agents:
            return

        # p[ick relay closest to the intended destination (if unicast)
        if msg.receiver_id is not None and msg.receiver_id in self._agent_map:
            target = self._agent_map[msg.receiver_id]
            relay_agents.sort(key=lambda r: (r.x - target.x) ** 2 + (r.y - target.y) ** 2)

        relay = relay_agents[0]
        buf = self._relay_buffers[relay.id]
        if len(buf) < self._buffer_size:
            forwarded = Message(
                sender_id=msg.sender_id,
                msg_type=MessageType.RELAY_FORWARD,
                payload={"original_type": msg.msg_type, **msg.payload},
                receiver_id=msg.receiver_id,
                hop_count=msg.hop_count + 1,
                timestamp=step,
            )
            buf.append(forwarded)

    def _process_relay_buffers(self, step: int) -> None:
        """
        For each relay, attempt to forward buffered messages to their
        destination now that neighbour lists have been rebuilt.
        """
        for relay_id, buf in list(self._relay_buffers.items()):
            relay = self._agent_map.get(relay_id)
            if relay is None or relay.status != AgentStatus.ACTIVE:
                continue
            relay_neighbours = self._neighbours.get(relay_id, [])
            relay_neighbour_ids = {n.id for n in relay_neighbours}

            remaining: list[Message] = []
            for msg in buf:
                delivered = False
                if msg.receiver_id is None:
                    # forward broadcast to relay's neighbours
                    for nb in relay_neighbours:
                        nb.receive(msg)
                        self._step_messages += 1
                    delivered = True
                elif msg.receiver_id in relay_neighbour_ids:
                    self._agent_map[msg.receiver_id].receive(msg)
                    self._step_messages += 1
                    delivered = True

                if not delivered:
                    remaining.append(msg)

            self._relay_buffers[relay_id] = remaining

    # Statistics
    def messages_per_agent(self) -> float:
        n_active = sum(1 for a in self._agents if a.status != AgentStatus.FAILED)
        if n_active == 0:
            return 0.0
        return self.total_messages / n_active

    def connectivity_fraction(self) -> float:
        """Fraction of active agents with at least one neighbour."""
        active = [a for a in self._agents if a.status == AgentStatus.ACTIVE]
        if not active:
            return 0.0
        connected = sum(1 for a in active if len(self._neighbours.get(a.id, [])) > 0)
        return connected / len(active)
