r"""
Agent-local Belief Map

Per-agent knowledge state. An agent only knows what it has personally
sensed or what has reached it through the CommNetwork.

The static terrain class is treated as a prior (orbital imagery), but
exploration state, science-target discovery, and science-target values are
private to the agent until explicitily observed or communicated.

Decision policies must plan against ``agent.belief``, never against the
global ``TerrainMap`` state, so that communication constraints
(range, occlusion, failures) actually affect behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import numpy as np

if TYPE_CHECKING:
    from ..terrain.map import Cell, TerrainMap


@dataclass
class Observation:
    """Facts about one cell at one point in the run."""

    x: int
    y: int
    has_science: bool
    science_value: float
    step: int


class BeliefMap:
    """Small per-agent world model.

    Cells start unknown. Sensing and received observations fill them in over
    time, so two agents could possibly have different views of the same terrain.
    """

    __slots__ = (
        "width",
        "height",
        "_known",
        "_has_science",
        "_science_value",
        "_last_seen",
    )

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._known = np.zeros((height, width), dtype=bool)
        self._has_science = np.zeros((height, width), dtype=bool)
        self._science_value = np.zeros((height, width), dtype=np.float32)
        self._last_seen = np.full((height, width), -1, dtype=np.int32)

    # Queries
    def is_known(self, x: int, y: int) -> bool:
        return bool(self._known[y, x])

    def last_seen(self, x: int, y: int) -> int:
        return int(self._last_seen[y, x])

    def science_value(self, x: int, y: int) -> float:
        return float(self._science_value[y, x])

    def has_science(self, x: int, y: int) -> bool:
        return bool(self._has_science[y, x])

    def science_targets(self) -> Iterator[tuple[int, int, float]]:
        """Yield (x, y, value) for every cell the agent currently believes
        still holds uncollected science."""
        ys, xs = np.where(self._has_science & (self._science_value > 0))
        for y, x in zip(ys.tolist(), xs.tolist()):
            yield x, y, float(self._science_value[y, x])

    def frontier_cells(
        self, terrain_map: "TerrainMap", ground: bool = True
    ) -> list[tuple[int, int]]:
        """Unknown cells adjacent to known cells, filtered by passability.

        Agents know the static terrain class a priori; but they don't
        know whether a given cell is explored or holds science. A
        frontier here is an unknown cell next to the agent that is also next to
        a known one."""
        frontiers: list[tuple[int, int]] = []
        h, w = self.height, self.width
        known = self._known
        for y in range(h):
            for x in range(w):
                if known[y, x]:
                    continue
                cell = terrain_map.cell_at(x, y)
                if ground and not cell.passable_ground:
                    continue
                if not ground and not cell.passable_air:
                    continue
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and known[ny, nx]:
                        frontiers.append((x, y))
                        break
        return frontiers

    # Updates
    def observe_cell(self, cell: "Cell", step: int) -> Observation | None:
        """Record a direct observation of `cell` at `step`. Returns an
        Observation describing the change(for optional broadcast), or
        None if this observation didn't add new information."""
        x, y = cell.x, cell.y
        if self._last_seen[y, x] >= step and self._known[y, x]:
            # Already have a same-or-newer record; but we still want to
            # capture value changes (e.g. this agent just collected).
            pass

        prev_known = bool(self._known[y, x])
        prev_value = float(self._science_value[y, x])
        prev_has = bool(self._has_science[y, x])

        val = float(cell.science_value) if cell.has_science_target else 0.0
        has_sci = bool(cell.has_science_target and val > 0.0)

        self._known[y, x] = True
        self._has_science[y, x] = has_sci
        self._science_value[y, x] = val
        self._last_seen[y, x] = step

        changed = not prev_known or prev_has != has_sci or prev_value != val
        if not changed:
            return None
        return Observation(x=x, y=y, has_science=has_sci, science_value=val, step=step)

    def merge(self, obs: Observation) -> bool:
        """Apply a remote observation. Keeps the freshest record per cell.
        Returns True if belief changed."""
        x, y = obs.x, obs.y
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        if self._last_seen[y, x] >= obs.step:
            return False
        val = float(obs.science_value)
        has_sci = bool(obs.has_science and val > 0.0)
        self._known[y, x] = True
        self._has_science[y, x] = has_sci
        self._science_value[y, x] = val if has_sci else 0.0
        self._last_seen[y, x] = obs.step
        return True

    def mark_collected(self, x: int, y: int, step: int) -> Observation:
        """Record that the science at (x,y) has been consumed. Returns the
        Observation to broadcast so peers can update."""
        self._known[y, x] = True
        self._has_science[y, x] = False
        self._science_value[y, x] = 0.0
        self._last_seen[y, x] = step
        return Observation(x=x, y=y, has_science=False, science_value=0.0, step=step)

    def reset(self) -> None:
        self._known.fill(False)
        self._has_science.fill(False)
        self._science_value.fill(0.0)
        self._last_seen.fill(-1)
