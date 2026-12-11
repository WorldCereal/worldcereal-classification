from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Union

import pandas as pd
from geojson import GeoJSON
from openeo import UDF, Connection, DataCube
from openeo.processes import array_create, power

from worldcereal.openeo.masking import scl_mask_raw_values
from worldcereal.openeo.s1_orbit import UncoveredS1Exception, select_s1_orbitstate_vvvh

# Spatial extent: bbox dict {"west", "south", "east", "north", "crs"},
# GeoJSON object or URL to a GeoJSON/(Geo)Parquet file.
SpatialExtent = Union[dict, GeoJSON, str]
# Temporal extent: [start_date, end_date] as "YYYY-MM-DD" strings.
TemporalExtent = Sequence[str]

# Collection band name -> WorldCereal band name
S2_L2A_BAND_MAPPING = {
    "B01": "S2-L2A-B01",
    "B02": "S2-L2A-B02",
    "B03": "S2-L2A-B03",
    "B04": "S2-L2A-B04",
    "B05": "S2-L2A-B05",
    "B06": "S2-L2A-B06",
    "B07": "S2-L2A-B07",
    "B08": "S2-L2A-B08",
    "B8A": "S2-L2A-B8A",
    "B09": "S2-L2A-B09",
    "B11": "S2-L2A-B11",
    "B12": "S2-L2A-B12",
    "AOT": "S2-L2A-AOT",
    "SCL": "S2-L2A-SCL",
    "SNW": "S2-L2A-SNW",
}
S1_GRD_BAND_MAPPING = {
    "VH": "S1-SIGMA0-VH",
    "HH": "S1-SIGMA0-HH",
    "HV": "S1-SIGMA0-HV",
    "VV": "S1-SIGMA0-VV",
}
COPERNICUS_30_BAND_MAPPING = {"DEM": "COP-DEM"}

WORLDCEREAL_S2_BANDS = [
    "S2-L2A-B02",
    "S2-L2A-B03",
    "S2-L2A-B04",
    "S2-L2A-B05",
    "S2-L2A-B06",
    "S2-L2A-B07",
    "S2-L2A-B08",
    "S2-L2A-B8A",
    "S2-L2A-B11",
    "S2-L2A-B12",
]

WORLDCEREAL_S1_BANDS = [
    "S1-SIGMA0-VH",
    "S1-SIGMA0-VV",
]

WORLDCEREAL_DEM_BANDS = ["elevation", "slope"]

WORLDCEREAL_METEO_BANDS = ["AGERA5-PRECIP", "AGERA5-TMEAN"]

WORLDCEREAL_BANDS = {
    "SENTINEL2": WORLDCEREAL_S2_BANDS,
    "SENTINEL1": WORLDCEREAL_S1_BANDS,
    "DEM": WORLDCEREAL_DEM_BANDS,
    "METEO": WORLDCEREAL_METEO_BANDS,
}


class InvalidTemporalContextError(Exception):
    pass


def _to_collection_bands(bands: List[str], mapping: Dict[str, str]) -> List[str]:
    reverse = {v: k for k, v in mapping.items()}
    return [reverse[band] for band in bands]


def _rename_to_worldcereal_bands(cube: DataCube, mapping: Dict[str, str]) -> DataCube:
    """Rename the collection bands present in the cube to WorldCereal band names."""
    mapping = {k: v for k, v in mapping.items() if k in cube.metadata.band_names}
    return cube.rename_labels(
        dimension="bands", target=list(mapping.values()), source=list(mapping.keys())
    )


def compress_backscatter_uint16(cube: DataCube) -> DataCube:
    """Convert two-band (VH, VV) backscatter power values to dB, scaled to uint16."""
    cube = cube.apply_dimension(
        dimension="bands",
        process=lambda x: array_create(
            [
                power(base=10, p=(10.0 * x[0].log(base=10) + 83.0) / 20.0),
                power(base=10, p=(10.0 * x[1].log(base=10) + 83.0) / 20.0),
            ]
        ),
    )
    return cube.linear_scale_range(1, 65534, 1, 65534)


def spatially_filter_cube(
    connection: Connection, cube: DataCube, spatial_extent: Optional[SpatialExtent]
) -> DataCube:
    """
    Apply spatial filtering to a data cube based on the given spatial extent.


    Parameters
    ----------
    connection : Connection
        The connection object used to interact with the openEO backend.
    cube : DataCube
        The input data cube to be spatially filtered.
    spatial_extent : Optional[SpatialExtent]
        The spatial extent used for filtering the data cube. It can be a bbox dict,
        a GeoJSON object, or a URL to a GeoJSON or Parquet file. If set to `None`,
        no spatial filtering will be applied.

    Returns
    -------
    DataCube
        The spatially filtered data cube.
    """
    if isinstance(spatial_extent, GeoJSON):
        cube = cube.filter_spatial(spatial_extent)
    elif isinstance(spatial_extent, dict):
        cube = cube.filter_bbox(spatial_extent)
    elif isinstance(spatial_extent, str):
        geometry = connection.load_url(
            spatial_extent,
            format=(
                "Parquet"
                if ".parquet" in spatial_extent or ".geoparquet" in spatial_extent
                else "GeoJSON"
            ),
        )
        cube = cube.filter_spatial(geometry)

    return cube


def select_best_s1_orbit_direction(
    spatial_extent: SpatialExtent,
    temporal_extent: TemporalExtent,
) -> str:
    """Selects the best Sentinel-1 orbit direction based on the given spatio-temporal context.

    Parameters
    ----------
    spatial_extent : SpatialExtent
        The spatial extent of the data (bbox dict or GeoJSON FeatureCollection).
    temporal_extent : TemporalExtent
        The temporal extent of the data.

    Returns
    -------
    str
        The selected orbit direction (either "ASCENDING" or "DESCENDING").
    """
    try:
        orbit_direction = select_s1_orbitstate_vvvh(spatial_extent, temporal_extent)
    except UncoveredS1Exception as exc:
        orbit_direction = "ASCENDING"
        print(
            f"Could not find any Sentinel-1 data for the given spatio-temporal context. "
            f"Using ASCENDING orbit direction as a last resort. Error: {exc}"
        )

    return orbit_direction


def raw_datacube_S2(
    connection: Connection,
    temporal_extent: TemporalExtent,
    bands: List[str],
    filter_tile: Optional[str] = None,
    distance_to_cloud_flag: Optional[bool] = True,
    additional_masks_flag: Optional[bool] = True,
    apply_mask_flag: Optional[bool] = False,
    tile_size: Optional[int] = None,
    target_epsg: Optional[int] = None,
    optical_mask_method: Literal[
        "mask_scl_dilation", "mask_scl_raw_values"
    ] = "mask_scl_dilation",
) -> DataCube:
    """Extract Sentinel-2 L2A datacube, resampled to 10m and cast to uint16.
    Raw data is extracted with no cloud masking applied by default (can be
    enabled by setting `apply_mask=True`). In additional to the raw band values
    a cloud-mask computed from the dilation of the SCL layer, as well as a
    rank mask from the BAP compositing are added.

    Parameters
    ----------
    connection : Connection
        OpenEO connection instance.
    temporal_extent : TemporalExtent
        [start_date, end_date] to extract data from.
    bands : List[str]
        List of Sentinel-2 bands to extract (WorldCereal names, e.g. `S2-L2A-B02`).
    filter_tile : Optional[str], optional
        Filter by tile ID, by default disabled. This forces the process to only
        one tile ID from the Sentinel-2 collection.
    apply_mask : bool, optional
        Apply cloud masking, by default False. Can be enabled for high
        optimization of memory usage.
    target_epsg : Optional[int], optional
        Target EPSG to resample the data, by default None.
    optical_mask_method : Literal["mask_scl_dilation", "mask_scl_raw_values"], optional
        Method to compute the optical mask, by default "mask_scl_dilation". Supported methods are:
            - "mask_scl_dilation": compute the mask from the dilation of the SCL layer, using the `to_scl_dilation_mask` process. This is the default.
            - "mask_scl_raw_values": compute the mask directly from the raw SCL values, without dilation. This is the least conservative method available and allows more data to come through.
    """

    # Correct the S2 tile ID if a filter is applied
    if filter_tile and not filter_tile.startswith("MGRS-"):
            filter_tile = f"MGRS-{filter_tile}"
    
    # Extract the SCL collection only
    scl_cube_properties = {"eo:cloud_cover": lambda val: val <= 95.0}
    if filter_tile:
        scl_cube_properties["grid:code"] = lambda val: val == filter_tile

    scl_cube = connection.load_collection(
        collection_id="SENTINEL2_L2A",
        bands=["SCL"],
        temporal_extent=list(temporal_extent),
        properties=scl_cube_properties,
    )

    # Resample to 10m resolution for the SCL layer, using optional target_epsg
    scl_cube = scl_cube.resample_spatial(projection=target_epsg, resolution=10)

    if optical_mask_method == "mask_scl_dilation":
        # Compute the SCL dilation mask
        scl_mask = scl_cube.process(
            "to_scl_dilation_mask",
            data=scl_cube,
            scl_band_name="SCL",
            kernel1_size=17,  # 17px dilation on a 10m layer
            kernel2_size=77,  # 77px dilation on a 10m layer
            mask1_values=[2, 4, 5, 6, 7],
            mask2_values=[3, 8, 9, 10, 11],
            erosion_kernel_size=3,
        ).rename_labels("bands", ["S2-L2A-SCL_DILATED_MASK"])
    elif optical_mask_method == "mask_scl_raw_values":
        # Compute the SCL raw values mask
        scl_mask = scl_mask_raw_values(scl_cube.filter_bands(["SCL"])).rename_labels(
            "bands", ["S2-L2A-SCL_DILATED_MASK"]
        )
    else:
        raise ValueError(
            f"Unknown optical_mask_method: {optical_mask_method}. "
            f"Supported methods are 'mask_scl_dilation' and 'mask_scl_raw_values'."
        )

    additional_masks = scl_mask

    if distance_to_cloud_flag:
        # Compute the distance to cloud and add it to the cube
        distance_to_cloud = scl_cube.apply_neighborhood(
            process=UDF.from_file(Path(__file__).parent / "udf_distance_to_cloud.py"),
            size=[
                {"dimension": "x", "unit": "px", "value": 256},
                {"dimension": "y", "unit": "px", "value": 256},
                {"dimension": "t", "unit": "null", "value": "P1D"},
            ],
            overlap=[
                {"dimension": "x", "unit": "px", "value": 16},
                {"dimension": "y", "unit": "px", "value": 16},
            ],
        ).rename_labels("bands", ["S2-L2A-DISTANCE-TO-CLOUD"])

        additional_masks = scl_mask.merge_cubes(distance_to_cloud)

    s2_properties = {"eo:cloud_cover": lambda val: val <= 95.0}
    if filter_tile:
        s2_properties["grid:code"] = lambda val: val == filter_tile

    s2_cube = connection.load_collection(
        collection_id="SENTINEL2_L2A",
        spatial_extent=None,
        temporal_extent=list(temporal_extent),
        bands=_to_collection_bands(bands, S2_L2A_BAND_MAPPING),
        properties=s2_properties,
    )
    if tile_size is not None:
        s2_cube.result_node().update_arguments(featureflags={"tilesize": tile_size})

    if additional_masks_flag:
        s2_cube = s2_cube.merge_cubes(additional_masks)

    s2_cube = s2_cube.resample_spatial(
        resolution=10, projection=target_epsg, method="near"
    )
    s2_cube = _rename_to_worldcereal_bands(s2_cube, S2_L2A_BAND_MAPPING)
    s2_cube = s2_cube.linear_scale_range(0, 65534, 0, 65534)

    if apply_mask_flag:
        s2_cube = s2_cube.mask(scl_mask)

    return s2_cube


def raw_datacube_S1(
    connection: Connection,
    temporal_extent: TemporalExtent,
    bands: List[str],
    target_resolution: float = 20.0,
    orbit_direction: Optional[str] = None,
    tile_size: Optional[int] = None,
    target_epsg: Optional[int] = None,
) -> DataCube:
    """Extract Sentinel-1 GRD sigma0 backscatter datacube.

    Parameters
    ----------
    connection : Connection
        OpenEO connection instance.
    temporal_extent : TemporalExtent
        [start_date, end_date] to extract data from.
    bands : List[str]
        List of Sentinel-1 bands to extract (WorldCereal names, e.g. `S1-SIGMA0-VV`).
    target_resolution : float, optional
        Target resolution to resample the data to, by default 20.0.
    orbit_direction : Optional[str], optional
        Orbit direction to filter the data, by default None.
    target_epsg : Optional[int], optional
        Target EPSG to resample the data to, by default None.
    """
    properties = {}
    if orbit_direction is not None:
        properties["sat:orbit_state"] = lambda orbit: orbit == orbit_direction
    properties["polarisation"] = lambda pol: pol == "VV&VH"

    s1_cube = connection.load_collection(
        collection_id="SENTINEL1_GRD",
        spatial_extent=None,
        temporal_extent=list(temporal_extent),
        bands=_to_collection_bands(bands, S1_GRD_BAND_MAPPING),
        properties=properties,
    )
    if tile_size is not None:
        s1_cube.result_node().update_arguments(featureflags={"tilesize": tile_size})

    s1_cube = s1_cube.sar_backscatter(
        elevation_model="COPERNICUS_30",
        coefficient="sigma0-ellipsoid",
        local_incidence_angle=False,
    )
    s1_cube = s1_cube.resample_spatial(
        resolution=target_resolution, projection=target_epsg, method="near"
    )
    return _rename_to_worldcereal_bands(s1_cube, S1_GRD_BAND_MAPPING)


def raw_datacube_DEM(
    connection: Connection,
    dem_collection: Optional[Dict[str, str]] = None,
    target_epsg: Optional[int] = None,
) -> DataCube:
    """Method to get the DEM datacube from the backend, merged with the
    slope loaded from the global slope collection.

    Parameters
    ----------
    connection : Connection
        OpenEO connection instance.
    dem_collection : Optional[Dict[str, str]], optional
        Dictionary with `collection_name` and `band_name` keys to specify
        a custom DEM collection to use. By default None, which uses the
        default COPERNICUS_30 collection.

    Returns
    -------
    DataCube
        openEO datacube with the DEM and slope data.
    """
    if dem_collection is None:
        dem_collection = {"collection_name": "COPERNICUS_30", "band_name": "COP-DEM"}
    else:
        assert (
            "collection_name" in dem_collection and "band_name" in dem_collection
        ), "custom `dem_collection` must have 'collection_name' and 'band_name' keys."

    is_cop30 = dem_collection["collection_name"] == "COPERNICUS_30"
    bands = [dem_collection["band_name"]]
    if is_cop30:
        bands = _to_collection_bands(bands, COPERNICUS_30_BAND_MAPPING)

    cube = connection.load_collection(
        collection_id=dem_collection["collection_name"],
        spatial_extent=None,
        temporal_extent=None,
        bands=bands,
        properties={},
    )
    if is_cop30:
        cube = cube.min_time()
        cube = _rename_to_worldcereal_bands(cube, COPERNICUS_30_BAND_MAPPING)

    cube = cube.rename_labels(dimension="bands", target=["elevation"])
    if dem_collection["collection_name"] == "COPERNICUS_90":
        cube = cube.min_time()

    # Load the slope from a global slope collection
    slope = connection.load_stac(
        "https://stac.openeo.vito.be/collections/COPERNICUS30_DEM_SLOPE",
        bands=["Slope"],
    ).rename_labels(dimension="bands", target=["slope"])
    # Client fix for CDSE, the openeo client might be unsynchronized with
    # the backend.
    if "t" not in slope.metadata.dimension_names():
        slope.metadata = slope.metadata.add_dimension("t", "2020-01-01", "temporal")
    slope = slope.min_time()

    # Ensure slope is in the same projection as DEM, if target_epsg is provided.
    if target_epsg is not None:
        slope = slope.resample_spatial(
            resolution=0, projection=target_epsg
        )  # resolution=0 leaves resolution unchanged

    # Slope is the base cube to merge DEM with, as it comes at 20m resolution.
    return slope.merge_cubes(cube)


def precomposited_datacube_METEO(
    connection: Connection,
    temporal_extent: TemporalExtent,
    compositing_window: Literal["month", "dekad"] = "month",
) -> DataCube:
    """Extract the precipitation and temperature AGERA5 data from a
    pre-composited and pre-processed collection. The data is stored in the
    CloudFerro S3 stoage, allowing faster access and processing from the CDSE
    backend.

    Limitations:
        - Only monthly composited data is available.
        - Only two bands are available: precipitation-flux and temperature-mean.
    """
    temporal_extent = list(temporal_extent)

    if compositing_window == "month":
        # Load precomposited monthly meteo data
        cube = connection.load_stac(
            url="https://stac.openeo.vito.be/collections/agera5_monthly_composite",
            temporal_extent=temporal_extent,
            bands=["precipitation-flux", "temperature-mean"],
        )
    elif compositing_window == "dekad":
        # Load precomposited dekadal meteo data
        cube = connection.load_stac(
            url="https://stac.openeo.vito.be/collections/agera5_dekadal_composite",
            temporal_extent=temporal_extent,
            bands=["precipitation-flux", "temperature-mean"],
        )

    # cube.result_node().update_arguments(featureflags={"tilesize": 1})
    cube = cube.rename_labels(
        dimension="bands", target=["AGERA5-PRECIP", "AGERA5-TMEAN"]
    )

    return cube


def worldcereal_preprocessed_inputs(
    connection: Connection,
    spatial_extent: SpatialExtent,
    temporal_extent: TemporalExtent,
    disable_s1: bool = False,
    disable_s2: bool = False,
    disable_meteo: bool = False,
    disable_dem: bool = False,
    validate_temporal_context: bool = True,
    s1_orbit_state: Optional[str] = None,
    tile_size: Optional[int] = None,
    s2_tile: Optional[str] = None,
    compositing_window: Literal["month", "dekad"] = "month",
    target_epsg: Optional[int] = None,
    optical_mask_method: Literal[
        "mask_scl_dilation", "mask_scl_raw_values"
    ] = "mask_scl_dilation",
    dem_collection: Optional[Dict[str, str]] = None,
) -> DataCube:
    # First validate the temporal context
    if validate_temporal_context:
        _validate_temporal_context(temporal_extent)

    # See if requested compositing method is supported
    assert compositing_window in [
        "month",
        "dekad",
    ], 'Compositing window must be either "month" or "dekad"'

    if disable_s1 and disable_s2:
        # Both cannot be skipped: one of them is needed as the spatial
        # reference grid onto which DEM/meteo are resampled.
        raise ValueError(
            "Cannot disable both S1 and S2 inputs at the same time: at least "
            "one of them must remain enabled to load worldcereal inputs."
        )

    s2_data = None
    if not disable_s2:
        # Extraction of S2
        s2_data = raw_datacube_S2(
            connection=connection,
            temporal_extent=temporal_extent,
            bands=WORLDCEREAL_S2_BANDS,
            filter_tile=s2_tile,
            # Distance-to-cloud only ends up in the graph with additional masks
            distance_to_cloud_flag=False,
            additional_masks_flag=False,
            apply_mask_flag=True,
            tile_size=tile_size,
            target_epsg=target_epsg,
            optical_mask_method=optical_mask_method,
        )

        s2_data = s2_data.aggregate_temporal_period(
            period=compositing_window, reducer="median", dimension="t"
        )

        # Cast to uint16
        s2_data = s2_data.linear_scale_range(0, 65534, 0, 65534)

    s1_data = None
    if not disable_s1:
        # Extraction of the S1 data
        # Decides on the orbit direction from the maximum overlapping area of
        # available products.
        if s1_orbit_state is None:
            s1_orbit_state = select_best_s1_orbit_direction(
                spatial_extent, temporal_extent
            )
        s1_data = raw_datacube_S1(
            connection=connection,
            temporal_extent=temporal_extent,
            bands=WORLDCEREAL_S1_BANDS,
            target_resolution=20.0,  # Compute the backscatter at 20m resolution, then upsample nearest neighbor when merging cubes
            orbit_direction=s1_orbit_state,
            tile_size=tile_size,
            target_epsg=target_epsg,
        )

        s1_data = s1_data.aggregate_temporal_period(
            period=compositing_window, reducer="mean", dimension="t"
        )
        s1_data = compress_backscatter_uint16(s1_data)

    # Grid onto which DEM/meteo are resampled: prefer S2 (matches historical
    # behaviour), falling back to S1 when S2 is disabled.
    reference_data = s2_data if s2_data is not None else s1_data

    if s2_data is not None and s1_data is not None:
        data = s2_data.merge_cubes(s1_data)
    else:
        data = reference_data

    if not disable_dem:
        dem_data = raw_datacube_DEM(
            connection=connection,
            dem_collection=dem_collection,
            target_epsg=target_epsg,
        )

        # Explicitly resample DEM with bilinear interpolation and based on the
        # reference grid; note: we avoid the source native projection to sidestep
        # issues at the edges because source data is not in UTM projection.
        dem_data = dem_data.resample_cube_spatial(reference_data, method="bilinear")

        # Cast DEM to UINT16
        dem_data = dem_data.linear_scale_range(0, 65534, 0, 65534)
        data = data.merge_cubes(dem_data)

    if not disable_meteo:
        meteo_data = precomposited_datacube_METEO(
            connection=connection,
            temporal_extent=temporal_extent,
            compositing_window=compositing_window,
        )

        # Explicitly resample meteo with bilinear interpolation and based on
        # the reference grid.
        meteo_data = meteo_data.resample_cube_spatial(reference_data, method="bilinear")

        data = data.merge_cubes(meteo_data)

    return data


def _validate_temporal_context(temporal_context: TemporalExtent) -> None:
    """validation method to ensure proper specification of temporal context.
    which requires that the start and end date are at the first and last day of a month.
    We also check if the temporal context does not span more than a year which is
    currently not supported.

    Parameters
    ----------
    temporal_context : TemporalExtent
        [start_date, end_date] to validate

    Raises
    ------
    InvalidTemporalContextError
        if start_date is not on the first day of a month or end_date
        is not on the last day of a month or the span is more than
        one year.
    """

    start_date, end_date = (pd.Timestamp(d) for d in temporal_context)

    if start_date != start_date.replace(
        day=1
    ) or end_date != end_date + pd.offsets.MonthEnd(0):
        error_msg = (
            "WorldCereal uses monthly compositing. For this to work properly, "
            "requested temporal range should start and end at the first and last "
            "day of a month. Instead, got: "
            f"{temporal_context[0]} - {temporal_context[1]}. "
            "You may use `worldcereal.preprocessing.correct_temporal_context()` "
            "to correct the temporal context."
        )
        raise InvalidTemporalContextError(error_msg)

    if pd.Timedelta(end_date - start_date).days > 365:
        error_msg = (
            "WorldCereal currently does not support temporal ranges spanning "
            "more than a year. Got: "
            f"{temporal_context[0]} - {temporal_context[1]}."
        )
        raise InvalidTemporalContextError(error_msg)


def correct_temporal_context(temporal_context: TemporalExtent) -> List[str]:
    """Corrects the temporal context to ensure that the start and end date are
    at the first and last day of a month as required by the WorldCereal processing.

    Parameters
    ----------
    temporal_context : TemporalExtent
        [start_date, end_date] to correct

    Returns
    -------
    List[str]
        corrected [start_date, end_date]
    """

    start_date, end_date = (pd.Timestamp(d) for d in temporal_context)

    start_date = start_date.replace(day=1)
    end_date = end_date + pd.offsets.MonthEnd(0)

    return [start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")]
