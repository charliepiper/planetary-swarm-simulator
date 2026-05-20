r"""
Real Terrain Loader — MOLA topography + CTX imagery

Builds a TerrainMap from real Mars orbital data:

    MOLA HRSC-blended DEM (200 m/px) -  elevation & derived slope
    THEMIS Day IR controlled mosaic - surface brightness / rock texture
        (100 m/px; a COG-streamable stand-in for MRO CTX, which is only
        distributed as large zipped regional tiles.)


    1. Load MOLA raster for region bbox, resample to grid, compute slope.
    2. Load CTX raster for the same bbox, compute local brightness
        std-dev as a rock-texture proxy.
    3. Feed normalised (slope, texture) into the same threshold
        classifier used by the procedural profiles, so the downstream
        simulator sees an identical `TerrainMap`.
    4. Craters, scarps, ridges emerge naturally from the real slope
        field - no parametric overlay is applied.

Three regions are registered, each with a 30 km x 30 km footprint:

    elysium_planitia  -  ~3.0°N, 135.0°E   (analog for open_plain)
    jezero_crater     -  ~18.4°N, 77.7°E   (analog for rocky_highland)
    terra_cimmeria    -  ~-35.0°S, 145.0°E (analog for crater_complex)

Expected data layout (see scripts/download_mars_tiles.py):

    swarm-core/data/mars/{region}/dem.tif       # MOLA elevation
    swarm-core/data/mars/{region}/imagery.tif   # THEMIS Day IR brightness

If a file is missing the loader should raise a clear error pointing at
the downloader. `rasterio` is an optional dependency; if it is not
installed a helpful `ImportError` is raised instead of failing
silently later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, generic_filter

from .classes import TerrainClass
from .map import TerrainMap

# Mean Martian radius in metres, used for km-to-degree conversion.
MARS_RADIUS_M = 3_389_500.0
CORE_ROOT = Path(__file__).resolve().parents[3]


# Slope thresholds used to classify real DEM tiles.
SLOPE_DEG_ROCKY_MIN = 2.0
SLOPE_DEG_MODERATE_MIN = 5.0
SLOPE_DEG_STEEP_MIN = 15.0
SLOPE_DEG_IMPASSABLE = 25.0

# Texture thresholds are percentiles within the tile.
TEXTURE_ROCKY_PCTILE = 0.55
TEXTURE_BOULDER_PCTILE = 0.85


@dataclass(frozen=True)
class RegionSpec:
    """Geographic definition of a real Mars study region."""

    name: str
    display_name: str
    center_lat: float
    center_lon: float
    footprint_km: float
    description: str


# Real regions used as analogues for the three procedural profiles.
REGIONS: dict[str, RegionSpec] = {
    "elysium_planitia": RegionSpec(
        name="elysium_planitia",
        display_name="Athabasca Valles / Cerberus Fossae",
        center_lat=9.0,
        center_lon=156.0,
        footprint_km=50.0,
        description=(
            "Young volcanic plain crossed by the Cerberus Fossae "
            "fracture system and Athabasca Valles outflow channels; "
            "the 'open plain with river-bed features' case."
        ),
    ),
    "jezero_crater": RegionSpec(
        name="jezero_crater",
        display_name="Jezero Crater (Perseverance landing site)",
        center_lat=18.4,
        center_lon=77.7,
        footprint_km=50.0,
        description=(
            "~45 km Noachian crater with an ancient fluvial delta, "
            "a clear raised rim and surrounding ejecta plain; "
            "mixed flat floor + rim gradient case."
        ),
    ),
    "terra_cimmeria": RegionSpec(
        name="terra_cimmeria",
        display_name="Terra Cimmeria (dense cratered highlands)",
        center_lat=-40.0,
        center_lon=145.0,
        footprint_km=50.0,
        description=(
            "Southern-highland Noachian terrain containing multiple "
            "overlapping impact craters; the crater-complex stress case."
        ),
    ),
}


def region_bbox(region: RegionSpec) -> tuple[float, float, float, float]:
    """Return (west, south, east, north) bounding box in degrees."""
    half = region.footprint_km * 1000.0 / 2.0
    dlat = np.degrees(half / MARS_RADIUS_M)
    dlon = np.degrees(half / (MARS_RADIUS_M * np.cos(np.radians(region.center_lat))))
    return (
        region.center_lon - dlon,
        region.center_lat - dlat,
        region.center_lon + dlon,
        region.center_lat + dlat,
    )


class RealTerrainLoader:
    """
    Build a TerrainMap from pre-downloaded MOLA + CTX GeoTIFFs.

    Usage::

        loader = RealTerrainLoader(width=100, height=100, seed=42)
        terrain_map = loader.load("jezero_crater")
    """

    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 42,
        data_root: Path | str | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(seed)
        if data_root is None:
            data_root = CORE_ROOT / "data" / "mars"
        self.data_root = Path(data_root)

    # Public entry
    def load(
        self,
        region_name: str,
        science_density: float = 0.05,
        science_value_range: tuple[float, float] = (1.0, 10.0),
    ) -> TerrainMap:
        if region_name not in REGIONS:
            raise ValueError(
                f"Unknown real region '{region_name}'. " f"Choose from: {list(REGIONS)}"
            )
        region = REGIONS[region_name]
        cell_size_m = region.footprint_km * 1000.0 / self.width

        dem = self._read_raster(region_name, "dem.tif")
        imagery = self._read_raster(region_name, "imagery.tif")

        slope_deg = self._elevation_to_slope_degrees(dem, cell_size_m)
        texture = self._imagery_to_texture_field(imagery)

        grid = self._classify(slope_deg, texture)
        terrain_map = TerrainMap(self.width, self.height, grid)

        self._place_science_targets(terrain_map, science_density, science_value_range)
        return terrain_map

    # Raster I/O
    def _read_raster(self, region_name: str, filename: str) -> np.ndarray:
        path = self.data_root / region_name / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing real-terrain tile: {path}\n"
                f"Run:  python -m scripts.download_mars_tiles --region {region_name}\n"
                f"(see data/mars/README.md for details)."
            )
        try:
            import rasterio
        except ImportError as e:
            raise ImportError(
                "RealTerrainLoader requires `rasterio` to read GeoTIFFs. "
                "Install with `pip install rasterio` (and `brew install gdal` on macOS)."
            ) from e

        with rasterio.open(path) as src:
            arr = src.read(1, out_shape=(self.height, self.width)).astype(np.float32)
        # replace nodata sentinels with local mean
        bad = ~np.isfinite(arr) | (arr < -1e6)
        if bad.any():
            arr[bad] = float(arr[~bad].mean()) if (~bad).any() else 0.0
        return arr

    # Derived fields
    def _elevation_to_slope_degrees(self, dem: np.ndarray, cell_size_m: float) -> np.ndarray:
        """Convert an elevation raster to a slope field in degrees.

        ``np.gradient`` gives dz per pixel; dividing by the cell size in
        metres yields tan(slope), which is converted to degrees. Using
        absolute physical units (rather than percentile-normalised
        values) means a genuinely flat region stays flat and a
        crater rim stays steep, independent of the rest of the tile.
        """
        dem = dem.astype(np.float32)
        # smooth elevation lightly before differentiating
        dem = gaussian_filter(dem, sigma=0.8)
        gy, gx = np.gradient(dem)
        tan_slope = np.sqrt(gx * gx + gy * gy) / cell_size_m
        return np.degrees(np.arctan(tan_slope))

    def _imagery_to_texture_field(self, imagery: np.ndarray) -> np.ndarray:
        """Convert orbital IR brightness to a [0, 1] rock-texture field.

        Rock-rich terrain shows high local brightness variance
        (thermal-contrast speckle in THEMIS Day IR; boulder shadows
        in visible imagery); flat regolith is smooth. Window std-dev
        is a useful proxy without needing illumination correction.
        """
        imagery = _normalise01(imagery.astype(np.float32))
        texture = generic_filter(imagery, np.std, size=3, mode="nearest")
        texture = gaussian_filter(texture, sigma=1.0)
        return _normalise01(texture)

    # Classification - physical slope degrees + IR-texture percentiles
    def _classify(self, slope_deg: np.ndarray, texture: np.ndarray) -> np.ndarray:
        """Map (slope_deg, texture) -> TerrainClass grid."""
        H, W = self.height, self.width
        grid = np.full((H, W), int(TerrainClass.FLAT_REGOLITH), dtype=np.int8)

        # physical slope thresholds (see module constants).
        grid = np.where(slope_deg >= SLOPE_DEG_IMPASSABLE, int(TerrainClass.IMPASSABLE), grid)
        grid = np.where(
            (slope_deg >= SLOPE_DEG_STEEP_MIN) & (slope_deg < SLOPE_DEG_IMPASSABLE),
            int(TerrainClass.STEEP_SLOPE),
            grid,
        )
        grid = np.where(
            (slope_deg >= SLOPE_DEG_MODERATE_MIN) & (slope_deg < SLOPE_DEG_STEEP_MIN),
            int(TerrainClass.MODERATE_SLOPE),
            grid,
        )
        grid = np.where(
            (slope_deg >= SLOPE_DEG_ROCKY_MIN) & (slope_deg < SLOPE_DEG_MODERATE_MIN),
            int(TerrainClass.ROCKY_FIELD),
            grid,
        )

        # txture overlay - promotes passable cells with high IR variance
        # to rocky / boulder classes. Thresholds are tile percentiles so
        # each region gets a realistic-looking fraction of rubble.
        passable = grid != int(TerrainClass.IMPASSABLE)
        tex_rocky = float(np.quantile(texture, TEXTURE_ROCKY_PCTILE))
        tex_boulder = float(np.quantile(texture, TEXTURE_BOULDER_PCTILE))
        grid = np.where(
            passable & (texture >= tex_boulder),
            int(TerrainClass.BOULDER_FIELD),
            grid,
        )
        # only promote FLAT cells to ROCKY via texture; don't downgrade
        # genuine slopes.
        flat_mask = grid == int(TerrainClass.FLAT_REGOLITH)
        grid = np.where(
            flat_mask & (texture >= tex_rocky) & (texture < tex_boulder),
            int(TerrainClass.ROCKY_FIELD),
            grid,
        )
        return grid.astype(np.int8)

    def _place_science_targets(
        self,
        terrain_map: TerrainMap,
        density: float,
        value_range: tuple[float, float],
    ) -> None:
        interesting_classes = {
            TerrainClass.BOULDER_FIELD,
            TerrainClass.CRATER_INTERIOR,
            TerrainClass.CRATER_RIM,
            TerrainClass.ROCKY_FIELD,
        }
        explorable = list(terrain_map.explorable_cells())
        n_targets = max(1, int(len(explorable) * density))
        weights = np.array(
            [4.0 if c.terrain_class in interesting_classes else 1.0 for c in explorable]
        )
        weights /= weights.sum()
        chosen = self.rng.choice(len(explorable), size=n_targets, replace=False, p=weights)
        v_lo, v_hi = value_range
        for idx in chosen:
            cell = explorable[idx]
            cell.has_science_target = True
            cell.science_value = float(self.rng.uniform(v_lo, v_hi))


def _normalise01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)
