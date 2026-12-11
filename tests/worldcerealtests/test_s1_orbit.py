import pystac
import pytest
from shapely.geometry import box, mapping

from worldcereal.openeo import s1_orbit
from worldcereal.openeo.s1_orbit import UncoveredS1Exception, select_s1_orbitstate_vvvh

BBOX = {"west": 5.0, "south": 51.0, "east": 5.1, "north": 51.1, "crs": 4326}
PERIOD = ["2021-01-01", "2021-03-31"]


def _item(geom, date):
    # Built like pystac_client does (from_dict), so properties keep "datetime".
    return pystac.Item.from_dict(
        {
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": f"S1_{date}",
            "geometry": mapping(geom),
            "bbox": list(geom.bounds),
            "properties": {"datetime": f"{date}T00:00:00Z"},
            "links": [],
            "assets": {},
        }
    )


def _fake_catalogue(monkeypatch, per_orbit):
    """Replace the CDSE STAC query with fixed items per orbit state."""

    def fake_query(bounds, temporal_extent, **filters):
        return iter(per_orbit[filters["sat:orbit_state"].upper()])

    monkeypatch.setattr(s1_orbit, "_query_cdse_catalogue_s1", fake_query)


COVERING = box(4.0, 50.0, 6.0, 52.0)
PARTIAL = box(5.05, 51.0, 6.0, 52.0)
DENSE_DATES = ["2021-01-15", "2021-02-10", "2021-03-10"]


def test_prefers_only_fully_covering_orbit(monkeypatch):
    _fake_catalogue(
        monkeypatch,
        {
            "ASCENDING": [_item(PARTIAL, d) for d in DENSE_DATES],
            "DESCENDING": [_item(COVERING, d) for d in DENSE_DATES],
        },
    )
    assert select_s1_orbitstate_vvvh(BBOX, PERIOD) == "DESCENDING"


def test_prefers_orbit_with_acceptable_temporal_gap(monkeypatch):
    _fake_catalogue(
        monkeypatch,
        {
            "ASCENDING": [_item(COVERING, d) for d in DENSE_DATES],
            "DESCENDING": [_item(COVERING, "2021-01-02")],
        },
    )
    assert select_s1_orbitstate_vvvh(BBOX, PERIOD) == "ASCENDING"


def test_falls_back_to_largest_intersected_area(monkeypatch):
    _fake_catalogue(
        monkeypatch,
        {
            "ASCENDING": [_item(COVERING, d) for d in DENSE_DATES],
            "DESCENDING": [_item(COVERING, d) for d in DENSE_DATES * 2],
        },
    )
    assert select_s1_orbitstate_vvvh(BBOX, PERIOD) == "DESCENDING"


def test_raises_when_no_orbit_covers_the_area(monkeypatch):
    _fake_catalogue(
        monkeypatch,
        {
            "ASCENDING": [_item(PARTIAL, d) for d in DENSE_DATES],
            "DESCENDING": [],
        },
    )
    with pytest.raises(UncoveredS1Exception):
        select_s1_orbitstate_vvvh(BBOX, PERIOD)


def test_accepts_projected_bbox(monkeypatch):
    seen = {}

    def fake_query(bounds, temporal_extent, **filters):
        seen["bounds"] = bounds
        return iter([_item(COVERING, d) for d in DENSE_DATES])

    monkeypatch.setattr(s1_orbit, "_query_cdse_catalogue_s1", fake_query)
    utm_bbox = {
        "west": 640000,
        "south": 5650000,
        "east": 641000,
        "north": 5651000,
        "crs": "EPSG:32631",
    }
    select_s1_orbitstate_vvvh(utm_bbox, PERIOD)
    west, south, east, north = seen["bounds"]
    assert 4.9 < west < east < 5.2 and 50.9 < south < north < 51.1
