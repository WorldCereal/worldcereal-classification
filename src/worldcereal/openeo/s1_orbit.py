"""Sentinel-1 orbit state selection based on the CDSE STAC catalogue.

Vendored from openeo-gfmap 0.4.9 (`openeo_gfmap.utils.catalogue`), restricted
to the CDSE catalogue and using plain spatial/temporal extents:

- spatial extent: GeoJSON FeatureCollection or bbox dict
  ``{"west", "south", "east", "north", "crs"}`` (crs defaults to EPSG:4326)
- temporal extent: ``[start_date, end_date]`` as ``YYYY-MM-DD`` strings
"""

from typing import Iterator, Sequence, Union

import geojson
import pandas as pd
import pystac
import requests
from loguru import logger
from pyproj.crs import CRS
from pystac_client import Client
from pystac_client.stac_api_io import StacApiIO
from rasterio.warp import transform_bounds
from requests.adapters import HTTPAdapter
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union
from urllib3.util.retry import Retry

CDSE_STAC_URL = "https://stac.dataspace.copernicus.eu/v1/"

DEFAULT_OPENEO_SENTINEL1_PROPERTY_FILTERS = [
    {
        "op": "in",
        "args": [
            {"property": "product:type"},
            ["IW_GRDH_1S", "IW_GRDH_1S_B", "IW_GRDH_1S_C"],
        ],
    },
]


class UncoveredS1Exception(Exception):
    """No Sentinel-1 product fully covers the requested spatio-temporal context."""


def _build_retry_session() -> requests.Session:
    retry = Retry(
        total=7,
        connect=7,
        read=7,
        status=7,
        backoff_factor=1.0,
        backoff_jitter=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST", "HEAD", "OPTIONS"]),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _query_cdse_catalogue_s1(
    bounds: Sequence[float], temporal_extent: Sequence[str], **filters
) -> Iterator[pystac.Item]:
    """Query the CDSE sentinel-1-grd STAC collection (auto-paginated, with retries)."""
    start_date, end_date = temporal_extent
    datetime_interval = f"{start_date}T00:00:00Z/{end_date}T00:00:00Z"

    filter_args = list(DEFAULT_OPENEO_SENTINEL1_PROPERTY_FILTERS)
    for key, value in filters.items():
        if value is not None:
            filter_args.append({"op": "=", "args": [{"property": key}, value]})
    cql_filter = (
        {"op": "and", "args": filter_args} if len(filter_args) > 1 else filter_args[0]
    )

    stac_io = StacApiIO(timeout=(10.0, 180.0))
    stac_io.session = _build_retry_session()

    try:
        client = Client.open(CDSE_STAC_URL, stac_io=stac_io)
        search = client.search(
            collections=["sentinel-1-grd"],
            bbox=list(bounds),
            datetime=datetime_interval,
            limit=200,
            filter_lang="cql2-json",
            filter=cql_filter,
            method="POST",
        )
        return search.items()
    except Exception as e:
        raise Exception(
            "Cannot check S1 catalogue on CDSE "
            f"(bbox={bounds}, datetime={datetime_interval}). Error: {e}"
        ) from e


def _parse_products(items: Iterator[pystac.Item]):
    geometries, timestamps = [], []
    for item in items:
        props = item.properties or {}
        dt = props.get("datetime") or props.get("start_datetime")
        if item.geometry is not None and dt is not None:
            geometries.append(shape(item.geometry))
            timestamps.append(pd.to_datetime(dt, utc=True))
        else:
            logger.warning(
                f"Cannot parse product {item.id}: missing geometry or timestamp."
            )
    return geometries, timestamps


def _compute_max_gap_days(temporal_extent: Sequence[str], timestamps: list) -> int:
    start_date, end_date = temporal_extent
    timestamps = pd.DatetimeIndex(
        sorted(
            [pd.to_datetime(start_date, utc=True)]
            + timestamps
            + [pd.to_datetime(end_date, utc=True)]
        )
    )
    return timestamps.to_series().diff().max().days


def _bounds_4326(spatial_extent: Union[geojson.FeatureCollection, dict]) -> tuple:
    if isinstance(spatial_extent, geojson.FeatureCollection):
        geometries = [shape(f["geometry"]) for f in spatial_extent["features"]]
        if len(geometries) == 1 and isinstance(geometries[0], Point):
            return geometries[0].buffer(0.0001).bounds
        return unary_union(geometries).bounds
    if isinstance(spatial_extent, dict) and {"west", "south", "east", "north"} <= set(
        spatial_extent
    ):
        bounds = (
            spatial_extent["west"],
            spatial_extent["south"],
            spatial_extent["east"],
            spatial_extent["north"],
        )
        epsg = CRS.from_user_input(spatial_extent.get("crs", 4326)).to_epsg()
        if epsg != 4326:
            bounds = transform_bounds(CRS.from_epsg(epsg), CRS.from_epsg(4326), *bounds)
        return tuple(bounds)
    raise ValueError(
        "Provided spatial extent is not a GeoJSON FeatureCollection or a bbox dict."
    )


def s1_area_per_orbitstate_vvvh(
    spatial_extent: Union[geojson.FeatureCollection, dict],
    temporal_extent: Sequence[str],
) -> dict:
    """Per orbit state: full overlap flag, max temporal gap (days) and intersected
    area of the available VV&VH products on CDSE."""
    bounds = _bounds_4326(spatial_extent)
    results = {}
    for orbit_state in ("ASCENDING", "DESCENDING"):
        products, timestamps = _parse_products(
            _query_cdse_catalogue_s1(
                bounds,
                temporal_extent,
                **{
                    "sat:orbit_state": orbit_state.lower(),
                    "sar:polarizations": ["VV", "VH"],
                },
            )
        )
        extent = box(*bounds)
        results[orbit_state] = {
            "full_overlap": unary_union(products).contains(extent),
            "max_temporal_gap": _compute_max_gap_days(temporal_extent, timestamps),
            "area": sum(p.intersection(extent).area for p in products),
        }
    return results


def select_s1_orbitstate_vvvh(
    spatial_extent: Union[geojson.FeatureCollection, dict],
    temporal_extent: Sequence[str],
    max_temporal_gap: int = 60,
) -> str:
    """Select the S1 orbit state, applying these rules in order:

    1. prefer the only orbit fully covering the requested bounds;
    2. prefer the only orbit with a max temporal gap under `max_temporal_gap` days;
    3. prefer the orbit with the largest cumulative intersected area.

    Raises
    ------
    UncoveredS1Exception
        If neither orbit state fully covers the requested bounds.
    """
    areas = s1_area_per_orbitstate_vvvh(spatial_extent, temporal_extent)
    asc, desc = areas["ASCENDING"], areas["DESCENDING"]
    asc_gap_too_large = asc["max_temporal_gap"] > max_temporal_gap
    desc_gap_too_large = desc["max_temporal_gap"] > max_temporal_gap

    if not asc["full_overlap"] and not desc["full_overlap"]:
        raise UncoveredS1Exception(
            "No product available to fully cover the requested area in both orbit states."
        )

    if asc["full_overlap"] and not desc["full_overlap"]:
        choice, reason = "ASCENDING", "Only orbit fully covering the requested area."
    elif desc["full_overlap"] and not asc["full_overlap"]:
        choice, reason = "DESCENDING", "Only orbit fully covering the requested area."
    elif asc_gap_too_large and not desc_gap_too_large:
        choice = "DESCENDING"
        reason = f"Only orbit with temporal gap under the threshold. {desc['max_temporal_gap']} days < {max_temporal_gap} days"
    elif desc_gap_too_large and not asc_gap_too_large:
        choice = "ASCENDING"
        reason = f"Only orbit with temporal gap under the threshold. {asc['max_temporal_gap']} days < {max_temporal_gap} days"
    elif asc["area"] > desc["area"]:
        choice = "ASCENDING"
        reason = f"Orbit has more cumulative intersected area. {asc['area']} > {desc['area']}"
    else:
        choice = "DESCENDING"
        reason = f"Orbit has more cumulative intersected area. {desc['area']} > {asc['area']}"

    logger.info(f"Selected orbit state: {choice}. Reason: {reason}")
    return choice
