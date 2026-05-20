"""
Download MOLA + CTX tiles for the three real Mars study regions.

Uses:
--------
MOLA elevation: pulled as a window from the USGS Astrogeology
    HRSC-MOLA blended global DEM (200 m/px, Cloud-Optimised GeoTIFF)
    via `rasterio`'s /vsicurl/ byte-range reader. Only the bytes
    covering our 30 km x 30 km bbox are transferred (~a few MB).

THEMIS Day IR: same mechanism — USGS controlled global THEMIS
    Day Infrared mosaic (100 m/px COG). Used as the brightness /
    rock-texture source. (The MRO CTX mosaic is distributed as
    large zipped regional tiles rather than a streaming COG, so
    THEMIS is the right match for the pipeline.)

If either host is unreachable the script prints the exact URL
you can download manually into `swarm-core/data/mars/{region}/`.

Usage::

    python -m scripts.download_mars_tiles                    # all regions
    python -m scripts.download_mars_tiles --region jezero_crater
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CORE_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

from swarm_sim.terrain.real_loader import REGIONS, RegionSpec, region_bbox  # noqa: E402

S3_BASE = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars"
MOLA_COG_URL = f"{S3_BASE}/HRSC_MOLA_Blend/Mars_HRSC_MOLA_BlendDEM_Global_200mp_v2.tif"
THEMIS_COG_URL = (
    f"{S3_BASE}/THEMIS_controlled_mosaics/AA_mosaics/"
    "THEMIS_DayIR_ControlledMosaics_100m_v2_oct2018.tif"
)


def download_region(region: RegionSpec, out_root: Path, force: bool = False) -> None:
    out_dir = out_root / region.name
    out_dir.mkdir(parents=True, exist_ok=True)
    west, south, east, north = region_bbox(region)
    print(f"\n== {region.display_name} ==")
    print(f"   bbox (W,S,E,N) = ({west:.3f}, {south:.3f}, {east:.3f}, {north:.3f})")

    dem_path = out_dir / "dem.tif"
    img_path = out_dir / "imagery.tif"

    try:
        import rasterio  # noqa: F401
    except ImportError:
        print(
            "   rasterio not installed. Install with:\n"
            "     brew install gdal && pip install rasterio\n"
            f"   Or download manually into {out_dir}/"
        )
        _print_manual_urls(region)
        return

    bbox = (west, south, east, north)
    for label, url, out_path in (
        ("MOLA DEM", MOLA_COG_URL, dem_path),
        ("THEMIS IR", THEMIS_COG_URL, img_path),
    ):
        if out_path.exists() and not force:
            print(f"   [skip] {out_path.name} already present")
            continue
        print(f"   fetching {label} window -> {out_path.name}")
        try:
            _fetch_window(url, out_path, bbox)
            print(f"   ok ({out_path.stat().st_size / 1024:.0f} KB)")
        except Exception as exc:
            print(f"   FAILED: {exc}")
            print(f"   Manual: {url}")
            print(f"           crop bbox {bbox} to {out_path}")


def _fetch_window(remote_url: str, out_path: Path, bbox: tuple[float, float, float, float]) -> None:
    """Read a bbox window from a remote COG and save as local GeoTIFF.

    `bbox` is (west, south, east, north) in degrees on the Mars 2000
    geographic frame. If the source raster is in a projected CRS
    (e.g. Mars Equidistant Cylindrical, metres), the bbox is first
    reprojected into that CRS.
    """
    import math as _m

    import rasterio
    from rasterio.windows import from_bounds

    vsipath = f"/vsicurl/{remote_url}"
    with rasterio.open(vsipath) as src:
        west, south, east, north = bbox
        if src.crs and src.crs.is_projected:
            # Project degrees to Mars Equidistant Cylindrical metres.
            # Mars equatorial radius (IAU 2000) = 3 396 190 m.
            R = 3_396_190.0

            def _proj(lon_deg: float, lat_deg: float) -> tuple[float, float]:
                return R * _m.radians(lon_deg), R * _m.radians(lat_deg)

            x0, y0 = _proj(west, south)
            x1, y1 = _proj(east, north)
            window = from_bounds(x0, y0, x1, y1, transform=src.transform)
        else:
            window = from_bounds(west, south, east, north, transform=src.transform)

        data = src.read(1, window=window)
        transform = src.window_transform(window)
        profile = src.profile.copy()
        profile.update(
            height=data.shape[0],
            width=data.shape[1],
            transform=transform,
            driver="GTiff",
            compress="deflate",
        )
        # Drop any tiling that assumed the full raster size
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile["tiled"] = False
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data, 1)


def _print_manual_urls(region: RegionSpec) -> None:
    print("   Manual download URLs:")
    print(f"     MOLA DEM (global):     {MOLA_COG_URL}")
    print(f"     THEMIS Day IR (global): {THEMIS_COG_URL}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--region",
        choices=list(REGIONS),
        action="append",
        help="Region to download (repeatable). Default: all three.",
    )
    p.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    p.add_argument(
        "--data-root", type=Path, default=CORE_ROOT / "data" / "mars", help="Where to write tiles."
    )
    args = p.parse_args()

    regions = args.region or list(REGIONS)
    args.data_root.mkdir(parents=True, exist_ok=True)

    for name in regions:
        download_region(REGIONS[name], args.data_root, force=args.force)

    print("\nDone. Load in Python via:")
    print("    from swarm_sim.terrain import RealTerrainLoader")
    print("    RealTerrainLoader(100, 100).load('jezero_crater')")


if __name__ == "__main__":
    main()
