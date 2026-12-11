"""Golden process-graph snapshots: the contract for removing openeo-gfmap.

Every case builds a process graph through the public worldcereal builders and compares it with a JSON
snapshot in `testresources/golden_graphs/`. The snapshots were generated with the openeo-gfmap based code;
the gfmap-free code must reproduce them exactly (see docs/gfmap_removal_plan.md).

Only the *inputs* of a case may be adapted to new signatures; never edit or regenerate the JSON files
without approval. Regenerate (approved changes only):

    WORLDCEREAL_REGENERATE_GOLDEN=1 pytest tests/worldcerealtests/test_golden_graphs.py
"""

import json
import os
from pathlib import Path

import geojson
import openeo
import pandas as pd
import pytest
from openeo_gfmap import BoundingBoxExtent, FetchType, TemporalContext
from openeo_gfmap.backend import Backend, BackendContext

import worldcereal.extract.patch_meteo as patch_meteo
import worldcereal.extract.patch_s1 as patch_s1
import worldcereal.extract.patch_s2 as patch_s2
import worldcereal.extract.patch_to_point_worldcereal as patch_to_point
import worldcereal.extract.patch_worldcereal as patch_worldcereal
import worldcereal.extract.point_worldcereal as point_worldcereal
import worldcereal.openeo.preprocessing as preprocessing
from worldcereal.job import (
    WorldCerealProductType,
    create_embeddings_process_graph,
    create_inference_process_graph,
    create_inputs_process_graph,
)

GOLDEN_DIR = Path(__file__).parent / "testresources" / "golden_graphs"
REGENERATE = os.environ.get("WORLDCEREAL_REGENERATE_GOLDEN") == "1"

CDSE_URL = "https://openeo.dataspace.copernicus.eu"
VITO_URL = "https://openeo.vito.be"
FAKE_ARTIFACT_URL = "https://example.com/golden/geometries.parquet"

BBOX = BoundingBoxExtent(
    west=631000, south=5650000, east=632000, north=5651000, epsg=32631
)
TEMPORAL = TemporalContext("2021-01-01", "2021-12-31")

POINTS = geojson.FeatureCollection(
    [
        geojson.Feature(
            geometry=geojson.Point(lonlat),
            properties={
                "sample_id": f"golden_{i}",
                "valid_time": "2021-06-15",
                "extract": 1,
                "h3index": "831fa5fffffffff",
            },
        )
        for i, lonlat in enumerate([(4.8655, 51.2201), (4.8702, 51.2233)])
    ]
)


def _assert_golden(name: str, graph) -> None:
    path = GOLDEN_DIR / f"{name}.json"
    graph = json.loads(json.dumps(graph))  # normalise tuples etc. to plain JSON
    if REGENERATE:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(graph, indent=2, sort_keys=True) + "\n")
    assert path.exists(), f"Missing snapshot {path}; regenerate with WORLDCEREAL_REGENERATE_GOLDEN=1"
    assert graph == json.loads(path.read_text())


def _graph(result):
    if isinstance(result, (list, tuple)):
        return [r.flat_graph() for r in result]
    return result.flat_graph()


@pytest.fixture(scope="module")
def cdse():
    return openeo.connect(CDSE_URL)


@pytest.fixture(scope="module")
def vito():
    return openeo.connect(VITO_URL)


@pytest.fixture
def capture_jobs(monkeypatch):
    """Make `create_job` return its arguments instead of calling the backend; stub network seams."""

    def fake_create_job(self, process_graph, title=None, job_options=None, **kwargs):
        return {"title": title, "job_options": job_options, "process_graph": process_graph}

    monkeypatch.setattr(openeo.Connection, "create_job", fake_create_job)
    for module in (patch_meteo, patch_s1, patch_s2, patch_worldcereal):
        monkeypatch.setattr(
            module, "upload_geoparquet_artifact", lambda *a, **k: FAKE_ARTIFACT_URL
        )
    monkeypatch.setattr(
        preprocessing, "select_best_s1_orbit_direction", lambda *a, **k: "DESCENDING"
    )


def _row(**fields) -> pd.Series:
    base = {
        "backend_name": Backend.CDSE.value,
        "start_date": "2021-01-01",
        "end_date": "2021-12-31",
        "s2_tile": "31UFS",
        "orbit_state": "ASCENDING",
        "geometry": geojson.dumps(POINTS),
    }
    base.update(fields)
    return pd.Series(base, name=0)


# --- job.py builders -----------------------------------------------------------------------------


def test_inputs_graph_default(cdse):
    cube = create_inputs_process_graph(
        spatial_extent=BBOX,
        temporal_extent=TEMPORAL,
        s1_orbit_state="ASCENDING",
        connection=cdse,
    )
    _assert_golden("inputs_default", _graph(cube))


def test_inputs_graph_dekad_rawscl_epsg_tile(cdse):
    cube = create_inputs_process_graph(
        spatial_extent=BBOX,
        temporal_extent=TEMPORAL,
        s1_orbit_state="DESCENDING",
        out_format="GTiff",
        tile_size=64,
        s2_tile="31UFS",
        target_epsg=32631,
        compositing_window="dekad",
        optical_mask_method="mask_scl_raw_values",
        connection=cdse,
    )
    _assert_golden("inputs_dekad_rawscl_epsg_tile", _graph(cube))


@pytest.mark.parametrize(
    "product_type", [WorldCerealProductType.CROPLAND, WorldCerealProductType.CROPTYPE]
)
def test_inference_graph(cdse, product_type):
    results = create_inference_process_graph(
        spatial_extent=BBOX,
        temporal_extent=TEMPORAL,
        product_type=product_type,
        s1_orbit_state="ASCENDING",
        target_epsg=32631,
        connection=cdse,
    )
    _assert_golden(f"inference_{product_type.value}", _graph(results))


def test_embeddings_graph(cdse):
    cube = create_embeddings_process_graph(
        spatial_extent=BBOX,
        temporal_extent=TEMPORAL,
        s1_orbit_state="ASCENDING",
        connection=cdse,
    )
    _assert_golden("embeddings", _graph(cube))


# --- worldcereal_preprocessed_inputs variants not covered by test_preprocessing.py --------------


@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("point_fetch", {"fetch_type": FetchType.POINT, "s1_orbit_state": "ASCENDING"}),
        ("s1_disabled", {"disable_s1": True}),
        ("s2_disabled", {"disable_s2": True, "s1_orbit_state": "ASCENDING"}),
        (
            "dem_copernicus90",
            {
                "s1_orbit_state": "ASCENDING",
                "dem_collection": {"collection_name": "COPERNICUS_90", "band_name": "DEM"},
            },
        ),
    ],
)
def test_preprocessed_inputs_variants(cdse, name, kwargs):
    cube = preprocessing.worldcereal_preprocessed_inputs(
        connection=cdse,
        backend_context=BackendContext(Backend.CDSE),
        spatial_extent=BBOX,
        temporal_extent=TEMPORAL,
        **kwargs,
    )
    _assert_golden(f"preprocessed_inputs_{name}", _graph(cube))


# --- extraction create_job_* builders ------------------------------------------------------------


def test_extraction_patch_s1(cdse, capture_jobs):
    job = patch_s1.create_job_patch_s1(_row(), cdse, "cdse", None)
    _assert_golden("extract_patch_s1", job)


def test_extraction_patch_s2(cdse, capture_jobs):
    job = patch_s2.create_job_patch_s2(_row(), cdse, "cdse", None)
    _assert_golden("extract_patch_s2", job)


def test_extraction_patch_meteo(vito, capture_jobs):
    # AGERA5 collection only exists on the VITO backend.
    job = patch_meteo.create_job_patch_meteo(_row(), vito, "vito", None)
    _assert_golden("extract_patch_meteo", job)


def test_extraction_patch_worldcereal(cdse, capture_jobs):
    job = patch_worldcereal.create_job_patch_worldcereal(_row(), cdse, "cdse", None)
    _assert_golden("extract_patch_worldcereal", job)


def test_extraction_point_worldcereal(cdse, capture_jobs):
    job = point_worldcereal.create_job_point_worldcereal(_row(), cdse, "cdse", None)
    _assert_golden("extract_point_worldcereal", job)


def test_extraction_patch_to_point(vito, capture_jobs):
    row = _row(ref_id="golden_ref_id", epsg=32631, geometry_url=FAKE_ARTIFACT_URL)
    job = patch_to_point.create_job_patch_to_point_worldcereal(row, vito, "vito", None, job_options={})
    _assert_golden("extract_patch_to_point", job)
