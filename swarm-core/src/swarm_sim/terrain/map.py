r"""
Layer 1 — Terrain Map

Provides the 2D grid queried by layers above it.

Each Cell stores:
    - terrain class and derived properties
    - science target metadata
    - runtime exploration state (updated by the engine)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from .classes import TERRAIN_PROPERTIES, CommOcclusion, TerrainClass, TerrainProperties


@dataclass
class Cell:
    """Single terrain cell."""

    x: int
    y: int
    terrain_class: TerrainClass
    props: TerrainProperties

    # Science target state.
    has_science_target: bool = False
    science_value: float = 0.0

    # Runtime state, reset at the start of each simulation run.
    explored: bool = False  # True once any agent has visited / sensed
    visited_by: list[int] = field(default_factory=list)  # agent IDs
    science_discovered: bool = False
    science_discovered_by: int | None = None

    # Convenience properties.
    @property
    def traversal_cost(self) -> float:
        return self.props.traversal_cost

    @property
    def comm_occlusion(self) -> CommOcclusion:
        return self.props.comm_occlusion

    @property
    def passable_ground(self) -> bool:
        return self.props.passable_ground

    @property
    def passable_air(self) -> bool:
        return self.props.passable_air

    @property
    def is_impassable(self) -> bool:
        return self.terrain_class == TerrainClass.IMPASSABLE

    def reset_runtime(self) -> None:
        self.explored = False
        self.visited_by = []
        self.science_discovered = False
        self.science_discovered_by = None


class TerrainMap:
    """
    2D grid of Cells.  Provides the upward interface used by all higher layers:
        - cell_at(x, y)
        - neighbours(x, y, include_diagonal)
        - traversal_cost(src, dst)
        - comm_occlusion_between(src, dst)
        - explorable_cells()        - excludes impassable
        - frontier_cells()          - unexplored cells adjacent to explored ones
    """

    def __init__(self, width: int, height: int, grid: np.ndarray) -> None:
        """
        Parameters
        ----------
        width, height : grid dimensions in cells
        grid          : (height, width) int array of TerrainClass values
        """
        assert grid.shape == (
            height,
            width,
        ), f"Grid shape {grid.shape} does not match {(height, width)}"
        self.width = width
        self.height = height
        self._grid = grid.astype(np.int8)

        # Build Cell objects (science targets added by the generator afterwards)
        self._cells: list[list[Cell]] = [
            [
                Cell(
                    x=x,
                    y=y,
                    terrain_class=TerrainClass(int(self._grid[y, x])),
                    props=TERRAIN_PROPERTIES[TerrainClass(int(self._grid[y, x]))],
                )
                for x in range(width)
            ]
            for y in range(height)
        ]

        # precompute explorable mask (not impassable)
        self._explorable_mask: np.ndarray = self._grid != int(TerrainClass.IMPASSABLE)
        self._n_explorable: int = int(self._explorable_mask.sum())

    # Cell access
    def cell_at(self, x: int, y: int) -> Cell:
        return self._cells[y][x]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    # Navigation helpers
    def neighbours(self, x: int, y: int, include_diagonal: bool = False) -> list[Cell]:
        """Return passable neighbouring cells (4- or 8-connected)."""
        deltas = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        if include_diagonal:
            deltas += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        result: list[Cell] = []
        for dx, dy in deltas:
            nx, ny = x + dx, y + dy
            if self.in_bounds(nx, ny):
                result.append(self._cells[ny][nx])
        return result

    def traversal_cost(self, src_x: int, src_y: int, dst_x: int, dst_y: int) -> float:
        """Cost to move from src to dst cell (uses destination terrain cost)."""
        dst = self._cells[dst_y][dst_x]
        return dst.traversal_cost

    def comm_occlusion_between(self, x1: int, y1: int, x2: int, y2: int) -> CommOcclusion:
        """
        Approximate line-of-sight occlusion by sampling the raster line
        between two points and taking the maximum occlusion encountered.
        """
        points = _bresenham_line(x1, y1, x2, y2)
        max_occ = CommOcclusion.NONE
        for px, py in points:
            if self.in_bounds(px, py):
                occ = self._cells[py][px].comm_occlusion
                if occ > max_occ:
                    max_occ = occ
        return max_occ

    # Coverage helpers
    def explorable_cells(self) -> Iterator[Cell]:
        """Yields all cells that are not impassable."""
        for y in range(self.height):
            for x in range(self.width):
                if self._explorable_mask[y, x]:
                    yield self._cells[y][x]

    def frontier_cells(self) -> list[Cell]:
        """
        Frontier = unexplored explorable cell with at least one explored
        neighbour.  Classic frontier-based exploration definition.
        """
        frontiers: list[Cell] = []
        for cell in self.explorable_cells():
            if not cell.explored:
                for nb in self.neighbours(cell.x, cell.y):
                    if nb.explored:
                        frontiers.append(cell)
                        break
        return frontiers

    def coverage_fraction(self) -> float:
        """Fraction of explorable cells that have been explored."""
        if self._n_explorable == 0:
            return 1.0
        n_explored = sum(
            1
            for y in range(self.height)
            for x in range(self.width)
            if self._explorable_mask[y, x] and self._cells[y][x].explored
        )
        return n_explored / self._n_explorable

    def exploration_grid(self) -> np.ndarray:
        """(height, width) bool array - True if cell explored."""
        arr = np.zeros((self.height, self.width), dtype=bool)
        for y in range(self.height):
            for x in range(self.width):
                arr[y, x] = self._cells[y][x].explored
        return arr

    def terrain_grid(self) -> np.ndarray:
        """(height, width) int8 array of TerrainClass values."""
        return self._grid.copy()

    def reset_runtime(self) -> None:
        """Clear all exploration state (call before each simulation run)."""
        for y in range(self.height):
            for x in range(self.width):
                self._cells[y][x].reset_runtime()

    @property
    def n_explorable(self) -> int:
        return self._n_explorable

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width


# Utility
def _bresenham_line(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Rasterise a line segment using Bresenham's algorithm."""
    points: list[tuple[int, int]] = []
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return points
