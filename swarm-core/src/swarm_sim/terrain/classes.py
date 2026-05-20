r"""
Terrain class definitions

Each class stores its traversal cost multiplier (wt), communication
occlusion level, and passability by agent type.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class TerrainClass(IntEnum):
    """Integer terrain labels stored in the terrain grid."""

    FLAT_REGOLITH = 0  # wt = 1.0 — baseline traversal
    ROCKY_FIELD = 1  # wt = 1.5 — minor boulder occlusion
    BOULDER_FIELD = 2  # wt = 2.5 — significant occlusion
    MODERATE_SLOPE = 3  # wt = 2.0 — elevation shadow
    STEEP_SLOPE = 4  # wt = 4.0 — severe shadow
    CRATER_INTERIOR = 5  # wt = 1.5 — comm shadow
    CRATER_RIM = 6  # wt = 3.0 — line-of-sight advantage
    IMPASSABLE = 7  # wt = ∞  — total blockage (cliff / crevasse)


class CommOcclusion(IntEnum):
    """Graded radio shadow levels."""

    NONE = 0
    MINOR = 1
    SIGNIFICANT = 2
    SEVERE = 3
    TOTAL = 4


@dataclass(frozen=True)
class TerrainProperties:
    traversal_cost: float
    comm_occlusion: CommOcclusion
    passable_ground: bool
    passable_air: bool
    display_color: str
    label: str


TERRAIN_PROPERTIES: dict[TerrainClass, TerrainProperties] = {
    TerrainClass.FLAT_REGOLITH: TerrainProperties(
        traversal_cost=1.0,
        comm_occlusion=CommOcclusion.NONE,
        passable_ground=True,
        passable_air=True,
        display_color="#C2A16C",
        label="Flat Regolith",
    ),
    TerrainClass.ROCKY_FIELD: TerrainProperties(
        traversal_cost=1.5,
        comm_occlusion=CommOcclusion.MINOR,
        passable_ground=True,
        passable_air=True,
        display_color="#9B7B55",
        label="Rocky Field",
    ),
    TerrainClass.BOULDER_FIELD: TerrainProperties(
        traversal_cost=2.5,
        comm_occlusion=CommOcclusion.SIGNIFICANT,
        passable_ground=True,
        passable_air=True,
        display_color="#7A5C3A",
        label="Boulder Field",
    ),
    TerrainClass.MODERATE_SLOPE: TerrainProperties(
        traversal_cost=2.0,
        comm_occlusion=CommOcclusion.SIGNIFICANT,
        passable_ground=True,
        passable_air=True,
        display_color="#A08060",
        label="Moderate Slope",
    ),
    TerrainClass.STEEP_SLOPE: TerrainProperties(
        traversal_cost=4.0,
        comm_occlusion=CommOcclusion.SEVERE,
        passable_ground=True,
        passable_air=True,
        display_color="#6B4E35",
        label="Steep Slope",
    ),
    TerrainClass.CRATER_INTERIOR: TerrainProperties(
        traversal_cost=1.5,
        comm_occlusion=CommOcclusion.SEVERE,
        passable_ground=True,
        passable_air=True,
        display_color="#8A6040",
        label="Crater Interior",
    ),
    TerrainClass.CRATER_RIM: TerrainProperties(
        traversal_cost=3.0,
        comm_occlusion=CommOcclusion.MINOR,
        passable_ground=True,
        passable_air=True,
        display_color="#B8906A",
        label="Crater Rim",
    ),
    TerrainClass.IMPASSABLE: TerrainProperties(
        traversal_cost=float("inf"),
        comm_occlusion=CommOcclusion.TOTAL,
        passable_ground=False,
        passable_air=False,
        display_color="#2D1A0E",
        label="Impassable",
    ),
}
