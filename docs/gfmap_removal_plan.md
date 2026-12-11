# Removing the `openeo-gfmap` dependency

Goal: worldcereal-classification depends only on the `openeo` Python client. `openeo-gfmap` is mostly a thin
wrapper around the client; it adds a layer to maintain and debug without adding value.
Reference style: `worldcereal-globalproduction/scripts/global_job_manager/Showcase-2026/udp.py`
(plain client code, guarded by `tests/test_udp.py`).

## Decisions

| Topic | Decision |
|---|---|
| Scope | Full removal, 4 stacked PRs (phase 0 to 3). `openeo-gfmap` leaves `pyproject.toml` in phase 3. |
| `TemporalContext` | Plain `[start_date, end_date]` list of ISO date strings (openEO `temporal_extent`). |
| `BoundingBoxExtent` | Plain openEO bbox dict `{"west", "south", "east", "north", "crs"}` (`crs` as an int EPSG code). |
| `Backend`, `BackendContext`, `BACKEND_CONNECTIONS`, `cdse_connection` | Dropped. Functions take an `openeo.Connection`. CDSE is assumed: code that branched on backend keeps only the CDSE path. |
| `FetchType` | Dropped. Only `POINT` changed behaviour (no distance-to-cloud): becomes an explicit boolean. |
| Real logic in gfmap (S1 orbit STAC query, S2 grid load/split, STAC constants, `split_stac`) | Vendor a minimal copy into worldcereal: only the functions actually used, no new features. |
| Equivalence guard | Golden process-graph JSON snapshots taken in phase 0 from the gfmap-based code. Later phases must reproduce them byte-for-byte. Any intended diff is listed in the PR and approved. |
| Back-compat | None. Breaking change, documented in the changelog (phase 3). |

## Branches (stacked)

```
main
 └─ gfmap-removal/phase-0-golden-graphs
     └─ gfmap-removal/phase-1-inference
         └─ gfmap-removal/phase-2-extraction
             └─ gfmap-removal/phase-3-cleanup
```

Each phase branches from the previous one. Merge in order. After a lower branch changes, rebase the ones above it.

## Protected tests

The snapshots are the contract. Phases 1 to 3 may change how the **inputs** to a golden test are written
(e.g. `TemporalContext(a, b)` becomes `[a, b]`), but never the expected JSON files:

- `tests/worldcerealtests/test_golden_graphs.py` + `tests/worldcerealtests/testresources/golden_graphs/*.json` (phase 0)
- Existing: `tests/worldcerealtests/test_preprocessing.py` + `testresources/preprocess_graph*.json`,
  `testresources/preprocess_from_patches_graph*.json`

Rule: a later phase that needs to regenerate a snapshot stops and asks first.

---

## Phase 0: golden graph snapshots (no production code change)

**Branch:** `gfmap-removal/phase-0-golden-graphs` from `main`.

**Does:**
- Add `tests/worldcerealtests/test_golden_graphs.py`. Each case builds a process graph with the current
  (gfmap-based) code and compares `flat_graph()` with a JSON file under `testresources/golden_graphs/`.
- Cases: `create_inputs_process_graph` (default, dekad + raw-SCL mask + target EPSG + S2 tile),
  `create_inference_process_graph` (cropland, croptype), `create_embeddings_process_graph`,
  `worldcereal_preprocessed_inputs` (point fetch, S1 disabled, S2 disabled, COPERNICUS_90 DEM),
  extraction `create_job_*` for patch_s1, patch_s2, patch_meteo, patch_worldcereal, point_worldcereal,
  patch_to_point.
- Network seams are monkeypatched (stable names that later phases must keep or update in the test):
  `upload_geoparquet_artifact` in each `worldcereal.extract.*` module,
  `worldcereal.openeo.preprocessing.select_best_s1_orbit_direction`, and `create_job` (captures the graph).
- Regenerate snapshots: `WORLDCEREAL_REGENERATE_GOLDEN=1 pytest tests/worldcerealtests/test_golden_graphs.py`.

**Done when:** `pytest tests/worldcerealtests/test_golden_graphs.py tests/worldcerealtests/test_preprocessing.py`
passes on the gfmap-based code.

**Handoff to phase 1:** the snapshots exist and are committed. Their test inputs are the only lines phase 1 may edit.

## Phase 1: inference path

**Branch:** `gfmap-removal/phase-1-inference` from phase 0.

**Modules:** `openeo/preprocessing.py`, `job.py`, `job_params.py`, `jobmanager.py`, `openeo/mapping.py`,
`seasons.py`, `utils/refdata.py`, `utils/map.py`, `rdm_api/rdm_interaction.py`, `local_inference.py` (docstrings),
and their tests.

**Does:**
- Inline the gfmap extractors (`build_sentinel2_l2a_extractor`, `build_sentinel1_grd_extractor`,
  `build_generic_extractor`) as direct `load_collection` / `resample_spatial` / `sar_backscatter` calls. Read
  `openeo-gfmap/src/openeo_gfmap/fetching/{s1,s2,generic,commons}.py` for the exact argument order: the graph must
  match the snapshot.
- Inline `median_compositing` / `mean_compositing` (`aggregate_temporal_period`) and
  `compress_backscatter_uint16` (`apply_dimension`, see `udp.py::_backscatter_to_uint16`).
- New `worldcereal/openeo/s1_orbit.py`: vendored `select_s1_orbitstate_vvvh`, `s1_area_per_orbitstate_vvvh`,
  `UncoveredS1Exception` (from `openeo_gfmap/utils/catalogue.py`), with tests against a fake catalogue response.
- Replace `TemporalContext` / `BoundingBoxExtent` / `Backend*` / `FetchType` in the listed modules with plain values.
- Extraction modules still import gfmap after this phase; they only receive the new signatures of
  `worldcereal.openeo.preprocessing` (adapt the call sites minimally).

**Done when:** all golden + preprocessing tests pass with unchanged JSON. No `openeo_gfmap` import is left in the
listed modules. The rest of `tests/worldcerealtests` passes (network-only tests excepted, listed in the PR).

**Handoff to phase 2:** list the new public signatures (start of `preprocessing.py` and `job.py`) in the PR body.

**Phase 1 status (done):**
- Plain values: temporal extent `[start, end]` (str), bbox `{"west","south","east","north","crs"}` (crs int or
  `"EPSG:xxxx"`). `backend_context` / `fetch_type` parameters are gone; CDSE is assumed
  (`worldcereal.job.CDSE_BACKEND_URL`). Job manager backend name is `"cdse"`.
- Also converted (they call the changed APIs): `scripts/udp/make_udp_{type,extent}.py`,
  `scripts/inference/{run_worldcereal_task_openeo,test_preprocessed_inputs_combinations}.py`.
- Left for phase 2 (still import gfmap): `extract/{common,utils,patch_s1,patch_s2,patch_meteo,patch_worldcereal,
  point_worldcereal,patch_to_point_worldcereal}.py`, `utils/production_grid.py` (`load_s2_grid`),
  `utils/upload.py` (`Backend`, `BACKEND_CONNECTIONS`). `patch_s1`/`patch_worldcereal`/`patch_to_point_worldcereal`
  should switch to `worldcereal.openeo.s1_orbit`.
- `tests/worldcerealtests/test_preprocessing.py` still imports `vito_connection` / `TemporalContext` for the
  `from_patches` tests (phase 2).
- Left for phase 3: `notebooks/notebook_utils/*` (e.g. `classification_app` uses `TemporalContext`, callers of
  `utils.map.get_bbox()` now get a dict), `scripts/stac/*`, `scripts/extractions/extract.py`.

## Phase 2: extraction

**Branch:** `gfmap-removal/phase-2-extraction` from phase 1.

**Modules:** `extract/*.py`, `utils/production_grid.py`, `utils/upload.py`, `extract/utils.py`.

**Does:**
- New `worldcereal/utils/s2_grid.py`: vendored `load_s2_grid`, `split_job_s2grid` (from
  `openeo_gfmap/manager/job_splitters.py`), with tests.
- Replace `manager._log` with a `logging.getLogger` logger.
- Plain values throughout. Use `s1_orbit.py` from phase 1.

**Done when:** extraction golden snapshots pass unchanged. No `openeo_gfmap` import is left under `src/`.

**Handoff to phase 3:** `grep -r openeo_gfmap src` is empty.

**Phase 2 status (done):**
- No `openeo_gfmap` import left under `src/` (only "Vendored from" docstrings in `s1_orbit.py`, `s2_grid.py`).
- `backend` parameter removed from `run_extractions`, `prepare_job_dataframe`, `_prepare_extraction_jobs` and
  all `create_job_dataframe_*`; job db `backend_name` is `"cdse"` (patch-to-point keeps `"terrascope"`).
- Version metadata: `version("worldcereal")`; NetCDF attribute `GFMAP_version` renamed to `worldcereal_version`.
- S2 grid cache moved to `~/.worldcereal/` (one-time re-download).
- Logging: gfmap `_log` replaced by `pipeline_log`. `split_job_s2grid` lost its unused `web_mercator` parameter.
- `AWSSTSCredentials.from_openeo_backend` accepts only `"cdse"`; connects via `authenticate_oidc()`, so gfmap's
  suffixed env vars (`OPENEO_AUTH_CLIENT_ID_CDSE`, ...) no longer apply; standard openEO env vars do.
- Left for phase 3: `scripts/extractions/extract.py` (`Backend`, `backend=` to `run_extractions`),
  `notebooks/notebook_utils/extractions_app.py` (gfmap `load_s2_grid`), `classification_app`, `classifier`,
  `dateslider`, notebooks using `cdse_connection` / `BoundingBoxExtent` / `TemporalContext`, `scripts/stac/*`.

## Phase 3: scripts, notebooks, cleanup

**Branch:** `gfmap-removal/phase-3-cleanup` from phase 2.

**Does:**
- `scripts/udp/*`, `scripts/stac/*` (vendor the used `stac.constants` + `split_collection_by_epsg`),
  `scripts/inference/*`, `scripts/extractions/extract.py`.
- `notebooks/notebook_utils/*`, active notebooks, `README.md`. `notebooks/trainings_deprecated/` stays as-is.
- Remove `openeo-gfmap` from `pyproject.toml` / `environment.yml`. Add a breaking-change note to the changelog.
- UDP JSON from `scripts/udp/make_udp_*.py`: diff before/after, must be identical.

**Done when:** `grep -r openeo_gfmap` returns only `trainings_deprecated/` and this file. A fresh env without
gfmap runs the full test suite.

**Phase 3 status (done):**
- `openeo-gfmap` removed from `pyproject.toml`. Remaining references: `trainings_deprecated/`, this file,
  "Vendored from" docstrings and the golden-graph test docstring.
- STAC `LICENSE`, `LICENSE_LINK`, `STAC_EXTENSIONS`, `SUMMARIES` moved to `worldcereal.stac.constants`;
  `split_collection_by_epsg` inlined in `scripts/stac/split_catalogue.py`.
- `notebook_utils` season windows are `[start, end]` string lists, bboxes are dicts with an int EPSG `crs`.
- Notebooks: `cdse_connection()` -> `openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()`,
  `TemporalContext` -> list, `BoundingBoxExtent` -> dict, `.to_datetime()` / `.start_date` replaced.
- No UDP script imported gfmap; UDP graphs are covered by the unchanged golden snapshots.
