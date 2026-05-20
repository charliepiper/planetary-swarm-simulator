# Mars Terrain Tiles

This directory contains the bundled real Mars terrain GeoTIFFs used by the
default simulator configuration.

Expected layout:

```text
swarm-core/data/mars/
  elysium_planitia/
    dem.tif       # MOLA elevation,  cropped to region bbox
    imagery.tif   # THEMIS Day IR,   cropped to region bbox
  jezero_crater/
    dem.tif
    imagery.tif
  terra_cimmeria/
    dem.tif
    imagery.tif
```

## Regions

| Region | Centre | Procedural analogue |
| --- | --- | --- |
| `elysium_planitia` | 3.0 N, 135.0 E | `open_plain` |
| `jezero_crater` | 18.4 N, 77.7 E | `rocky_highland` |
| `terra_cimmeria` | 35.0 S, 145.0 E | `crater_complex` |

## Download

The repository includes the current cropped tiles. To refresh them:

```bash
brew install gdal
python -m pip install rasterio
python -m scripts.download_mars_tiles --force
```

The script pulls windowed reads from:

  - USGS Astrogeology HRSC-MOLA blended DEM (200 m/px, global COG)
  - USGS THEMIS Day IR controlled mosaic (100 m/px, global COG)

Only the bytes covering each bbox are transferred (~few MB per region).

Note: the MRO CTX global mosaic (Murray Lab) is only distributed as
large zipped regional tiles, not a streaming COG, so THEMIS Day IR is
used here as the real-orbital-imagery source for rock-texture detection.

The `.gitignore` in this directory allows the committed `.tif` tiles while
still ignoring stray local files.
