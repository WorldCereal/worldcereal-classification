import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from worldcereal.utils import s2_grid

FAKE_GRID = gpd.GeoDataFrame(
    {"tile": ["31UFS", "31UGS"]},
    geometry=[box(0, 50, 1, 51), box(1, 50, 2, 51)],
    crs=4326,
)


@pytest.fixture
def fake_grid(monkeypatch):
    monkeypatch.setattr(s2_grid, "load_s2_grid", lambda web_mercator=False: FAKE_GRID)


def _points(xs, crs=4326):
    gdf = gpd.GeoDataFrame(
        {"sample_id": [f"s{i}" for i in range(len(xs))]},
        geometry=[Point(x, 50.5) for x in xs],
        crs=4326,
    )
    return gdf.to_crs(crs)


def test_split_groups_by_tile_and_keeps_crs(fake_grid):
    samples = _points([0.2, 0.4, 1.5], crs=3857)

    jobs = s2_grid.split_job_s2grid(samples)

    assert sorted(j.tile.iloc[0] for j in jobs) == ["31UFS", "31UGS"]
    assert sorted(len(j) for j in jobs) == [1, 2]
    assert all(j.crs.to_epsg() == 3857 for j in jobs)
    assert all("centroid" not in j.columns for j in jobs)


def test_split_respects_max_points(fake_grid):
    jobs = s2_grid.split_job_s2grid(_points([0.1, 0.2, 0.3, 0.4, 0.5]), max_points=2)

    assert [len(j) for j in jobs] == [2, 2, 1]
    assert all(list(j.index) == list(range(len(j))) for j in jobs)


def test_split_requires_crs(fake_grid):
    samples = _points([0.2]).set_crs(None, allow_override=True)

    with pytest.raises(ValueError, match="CRS"):
        s2_grid.split_job_s2grid(samples)


def test_load_s2_grid_downloads_once_then_uses_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(s2_grid, "S2_GRID_CACHE_DIR", tmp_path)
    source = tmp_path / "source.parquet"
    FAKE_GRID.to_parquet(source)
    calls = []

    class FakeResponse:
        status_code = 200
        content = source.read_bytes()

    def fake_get(url, timeout):
        calls.append(url)
        return FakeResponse()

    monkeypatch.setattr(s2_grid.requests, "get", fake_get)

    first = s2_grid.load_s2_grid()
    second = s2_grid.load_s2_grid()

    assert len(calls) == 1
    assert calls[0].endswith("/s2grid_voronoi_4326.parquet")
    assert (tmp_path / "s2grid_voronoi_4326.parquet").exists()
    assert list(first.tile) == list(second.tile) == ["31UFS", "31UGS"]
