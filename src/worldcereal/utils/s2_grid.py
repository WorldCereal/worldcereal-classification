"""Sentinel-2 tile grid: loading and splitting samples per tile.

Vendored from openeo-gfmap 0.4.9 (`openeo_gfmap.manager.job_splitters`).
"""

from pathlib import Path
from typing import List

import geopandas as gpd
import requests
from loguru import logger

S2_GRID_CACHE_DIR = Path.home() / ".worldcereal"
S2_GRID_BASE_URL = "https://s3.waw3-1.cloudferro.com/project_dependencies/s2_grids"


def load_s2_grid(web_mercator: bool = False) -> gpd.GeoDataFrame:
    """Return the S2 tile grid (Voronoi cells, `tile` + `geometry` columns),
    downloading it to `~/.worldcereal/` on first use."""
    filename = f"s2grid_voronoi_{3857 if web_mercator else 4326}.parquet"
    gdf_path = S2_GRID_CACHE_DIR / filename

    if not gdf_path.exists():
        logger.info("S2 grid not found, downloading it.")
        gdf_path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(f"{S2_GRID_BASE_URL}/{filename}", timeout=180)
        if response.status_code != 200:
            raise ValueError(
                "Failed to download the S2 grid. "
                f"Status code: {response.status_code}"
            )
        gdf_path.write_bytes(response.content)
    return gpd.read_parquet(gdf_path)


def split_job_s2grid(
    polygons: gpd.GeoDataFrame, max_points: int = 500
) -> List[gpd.GeoDataFrame]:
    """Split geometries into groups per S2 tile (by centroid), each with at most
    `max_points` rows. Adds a `tile` column; keeps the input CRS."""
    if "geometry" not in polygons.columns:
        raise ValueError("The GeoDataFrame must contain a 'geometry' column.")
    if polygons.crs is None:
        raise ValueError("The GeoDataFrame must contain a CRS")

    original_crs = polygons.crs
    polygons = polygons.to_crs(epsg=4326)
    polygons["centroid"] = polygons.geometry.centroid

    polygons = gpd.sjoin(
        polygons.set_geometry("centroid"),
        load_s2_grid()[["tile", "geometry"]],
        predicate="intersects",
    ).drop(columns=["index_right", "centroid"])
    polygons = polygons.set_geometry("geometry").to_crs(original_crs)

    split_datasets = []
    for _, sub_gdf in polygons.groupby("tile"):
        for i in range(0, len(sub_gdf), max_points):
            split_datasets.append(sub_gdf.iloc[i : i + max_points].reset_index(drop=True))
    return split_datasets
