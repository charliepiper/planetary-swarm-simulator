"""Procedural terrain generation for the three study profiles, deprecated"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .classes import TerrainClass
from .map import TerrainMap


@dataclass
class _TerrainProfile:
    """Thresholds used to build one terrain profile."""

    # elevation classification, after normalisation to [0, 1].
    flat_max_elev: float  # below -> flat regolith
    rocky_max_elev: float  # below -> rocky field
    moderate_slope_max_elev: float  # below -> moderate slope
    steep_slope_max_elev: float  # below -> steep slope
    # above -> cliff / impassable

    # Rock density classification, also normalised to [0, 1].
    rocky_min_density: float  # above -> rocky field (overrides elevation)
    boulder_min_density: float  # above -> boulder field (overrides elevation)

    # Crater placement
    n_craters: int
    crater_radius_range: tuple[int, int]  # cells
    crater_rim_fraction: float  # rim width as fraction of radius

    # Elevation noise parameters
    elev_sigma: float  # gaussian smoothing kernel (cells)
    rock_sigma: float

    # None means use the config-level science density.
    science_density: float | None = None


_PROFILES: dict[str, _TerrainProfile] = {
    "open_plain": _TerrainProfile(
        flat_max_elev=0.70,
        rocky_max_elev=0.80,
        moderate_slope_max_elev=0.88,
        steep_slope_max_elev=0.95,
        rocky_min_density=0.70,
        boulder_min_density=0.88,
        n_craters=2,
        crater_radius_range=(4, 8),
        crater_rim_fraction=0.25,
        elev_sigma=10.0,
        rock_sigma=4.0,
        science_density=0.03,
    ),
    "rocky_highland": _TerrainProfile(
        flat_max_elev=0.45,
        rocky_max_elev=0.65,
        moderate_slope_max_elev=0.80,
        steep_slope_max_elev=0.92,
        rocky_min_density=0.50,
        boulder_min_density=0.75,
        n_craters=4,
        crater_radius_range=(6, 14),
        crater_rim_fraction=0.30,
        elev_sigma=7.0,
        rock_sigma=3.0,
        science_density=0.06,
    ),
    "crater_complex": _TerrainProfile(
        flat_max_elev=0.30,
        rocky_max_elev=0.50,
        moderate_slope_max_elev=0.65,
        steep_slope_max_elev=0.80,
        rocky_min_density=0.45,
        boulder_min_density=0.65,
        n_craters=8,
        crater_radius_range=(8, 20),
        crater_rim_fraction=0.35,
        elev_sigma=5.0,
        rock_sigma=2.5,
        science_density=0.08,
    ),
}


class TerrainGenerator:
    """
    Generates a TerrainMap for a given profile.

    Usage::

        gen = TerrainGenerator(width=100, height=100, seed=42)
        terrain_map = gen.generate("rocky_highland", science_density=0.05)
    """

    def __init__(self, width: int, height: int, seed: int = 42) -> None:
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(seed)

    def generate(
        self,
        profile_name: str,
        science_density: float = 0.05,
        science_value_range: tuple[float, float] = (1.0, 10.0),
    ) -> TerrainMap:
        """Generate and return a fully initialised TerrainMap."""
        if profile_name not in _PROFILES:
            raise ValueError(
                f"Unknown terrain profile '{profile_name}'. " f"Choose from: {list(_PROFILES)}"
            )
        profile = _PROFILES[profile_name]
        effective_density = profile.science_density or science_density

        # Step 1: generate base noise layers
        elev = self._smooth_noise(profile.elev_sigma)
        rock = self._smooth_noise(profile.rock_sigma)

        # Step 2: classify cells
        grid = self._classify(elev, rock, profile)

        # Step 3: overlay craters
        grid = self._place_craters(grid, profile)

        # Step 4: build map
        terrain_map = TerrainMap(self.width, self.height, grid)

        # Step 5: place science targets
        self._place_science_targets(terrain_map, effective_density, science_value_range)

        return terrain_map

    # Internal steps
    def _smooth_noise(self, sigma: float) -> np.ndarray:
        """Return a (height, width) float array in [0, 1]."""
        raw = self.rng.random((self.height, self.width))
        smoothed = gaussian_filter(raw, sigma=sigma)
        lo, hi = smoothed.min(), smoothed.max()
        if hi > lo:
            smoothed = (smoothed - lo) / (hi - lo)
        return smoothed

    def _classify(self, elev: np.ndarray, rock: np.ndarray, p: _TerrainProfile) -> np.ndarray:
        """Map continuous noise to TerrainClass integers."""
        H, W = self.height, self.width
        grid = np.full((H, W), int(TerrainClass.FLAT_REGOLITH), dtype=np.int8)

        # Elevation-based classification (coarse, applied first)
        grid = np.where(elev > p.steep_slope_max_elev, int(TerrainClass.IMPASSABLE), grid)
        grid = np.where(
            (elev > p.moderate_slope_max_elev) & (elev <= p.steep_slope_max_elev),
            int(TerrainClass.STEEP_SLOPE),
            grid,
        )
        grid = np.where(
            (elev > p.rocky_max_elev) & (elev <= p.moderate_slope_max_elev),
            int(TerrainClass.MODERATE_SLOPE),
            grid,
        )
        grid = np.where(
            (elev > p.flat_max_elev) & (elev <= p.rocky_max_elev),
            int(TerrainClass.ROCKY_FIELD),
            grid,
        )
        # Flat below flat_max_elev - already set as default

        # Rock density overrides (on top of elevation classification)
        passable_mask = grid != int(TerrainClass.IMPASSABLE)
        grid = np.where(
            passable_mask & (rock > p.boulder_min_density),
            int(TerrainClass.BOULDER_FIELD),
            grid,
        )
        grid = np.where(
            passable_mask & (rock > p.rocky_min_density) & (rock <= p.boulder_min_density),
            int(TerrainClass.ROCKY_FIELD),
            grid,
        )

        return grid.astype(np.int8)

    def _place_craters(self, grid: np.ndarray, p: _TerrainProfile) -> np.ndarray:
        """Stamp parametric craters (interior + rim) onto the grid."""
        grid = grid.copy()
        r_min, r_max = p.crater_radius_range

        for _ in range(p.n_craters):
            cx = int(self.rng.integers(r_max, self.width - r_max))
            cy = int(self.rng.integers(r_max, self.height - r_max))
            radius = int(self.rng.integers(r_min, r_max + 1))
            rim_width = max(1, int(radius * p.crater_rim_fraction))

            for dy in range(-radius - rim_width, radius + rim_width + 1):
                for dx in range(-radius - rim_width, radius + rim_width + 1):
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < self.width and 0 <= ny < self.height):
                        continue
                    dist = np.sqrt(dx * dx + dy * dy)
                    if dist <= radius - rim_width:
                        grid[ny, nx] = int(TerrainClass.CRATER_INTERIOR)
                    elif dist <= radius:
                        grid[ny, nx] = int(TerrainClass.CRATER_RIM)

        return grid

    def _place_science_targets(
        self,
        terrain_map: TerrainMap,
        density: float,
        value_range: tuple[float, float],
    ) -> None:
        """
        Place science targets on explorable cells using a Poisson-like process.
        Targets cluster near geologically interesting terrain classes
        (boulder fields, crater interiors, crater rims).
        """
        interesting_classes = {
            TerrainClass.BOULDER_FIELD,
            TerrainClass.CRATER_INTERIOR,
            TerrainClass.CRATER_RIM,
            TerrainClass.ROCKY_FIELD,
        }
        explorable = list(terrain_map.explorable_cells())
        n_targets = max(1, int(len(explorable) * density))

        # Weight interesting cells 4x higher than plain cells
        weights = np.array(
            [4.0 if c.terrain_class in interesting_classes else 1.0 for c in explorable]
        )
        weights /= weights.sum()

        chosen_indices = self.rng.choice(len(explorable), size=n_targets, replace=False, p=weights)
        v_lo, v_hi = value_range
        for idx in chosen_indices:
            cell = explorable[idx]
            cell.has_science_target = True
            cell.science_value = float(self.rng.uniform(v_lo, v_hi))
