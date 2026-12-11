"""Paved roads: one width per route from aerial photos. Land cover from photos without a mottled look."""

import numpy as np
from shapely.geometry import LineString, box

from regionmap import generate, osm, roadwidth
from regionmap import params as P
from regionmap.blocks import ID
from regionmap.region import TILE, Region
from regionmap.sources import aerial, pavement

GREY, GREEN = (128, 128, 130), (90, 140, 60)


class FlatDEM:
    name = "flat"

    def sample(self, lat, lon):
        return np.full(np.shape(lat), 10.0)


def _region():
    r = Region((35.0, 139.0, 35.005, 139.005), scale=1.0)
    tx, tz = r.tiles()[0]
    return r, tx, tz, tz + TILE // 2 + 0.5


def _road(x0, x1, z, width=4, name="", kind="residential", osm_id=1, surface="asphalt"):
    return osm.Road(LineString([(x0, z), (x1, z)]), width, surface, 4, False, False, osm_id, kind, name=name)


def _photo(monkeypatch, reg, grey, have=lambda x, z: np.ones(np.shape(x), bool)):
    """Fake photos: grey where grey(x, z) (block coordinates), green elsewhere."""
    def sample_rgb(src, z, lat, lon):
        x, zb = reg.to_block(np.asarray(lat), np.asarray(lon))
        rgb = np.where(grey(x, zb)[..., None], np.array(GREY, np.float32), np.array(GREEN, np.float32))
        return rgb.astype(np.float32), have(x, zb)
    monkeypatch.setattr(pavement, "sample_rgb", sample_rgb)


def _apply(reg, roads, buildings=()):
    return roadwidth.apply(roads, list(buildings), reg, "gsi", 18, 6.0)


def test_route_takes_the_width_the_photo_shows(monkeypatch):
    reg, tx, tz, zc = _region()
    road = _road(tx, tx + 200, zc, width=4)
    _photo(monkeypatch, reg, lambda x, z: np.abs(z - zc) < 5)  # 10 m of asphalt
    assert _apply(reg, [road]) == (1, 0)
    assert 9 <= road.width <= 11


def test_one_mean_width_along_the_whole_route(monkeypatch):
    """A road that is 6 m wide on one half and 10 m on the other gets one width, the mean."""
    reg, tx, tz, zc = _region()
    a = _road(tx, tx + 100, zc, name="県道1号", osm_id=1)
    b = _road(tx + 100, tx + 200, zc, name="県道1号", osm_id=2)
    _photo(monkeypatch, reg, lambda x, z: np.abs(z - zc) < np.where(x < tx + 100, 3, 5))
    assert _apply(reg, [a, b]) == (1, 0)
    assert a.width == b.width
    assert 7 <= a.width <= 9


def test_without_a_clear_photo_the_osm_width_stays(monkeypatch):
    reg, tx, tz, zc = _region()
    trees = _road(tx, tx + 200, zc, width=6)
    _photo(monkeypatch, reg, lambda x, z: np.zeros(np.shape(x), bool))  # trees over the whole road
    nophoto = _road(tx, tx + 200, zc + 40, width=4, osm_id=2, kind="tertiary")
    assert _apply(reg, [trees, nophoto]) == (0, 2)
    assert (trees.width, nophoto.width) == (6, 4)


def test_open_paved_area_is_not_a_road_edge(monkeypatch):
    reg, tx, tz, zc = _region()
    road = _road(tx, tx + 200, zc, width=4)
    _photo(monkeypatch, reg, lambda x, z: np.abs(z - zc) < 40)  # a car park all around
    assert _apply(reg, [road]) == (0, 1)
    assert road.width == 4


def test_a_building_ends_the_road(monkeypatch):
    reg, tx, tz, zc = _region()
    road = _road(tx, tx + 200, zc, width=4)
    house = osm.Building(box(tx - 10, zc + 3, tx + 210, zc + 12), 9, {"building": "house"})
    _photo(monkeypatch, reg, lambda x, z: np.abs(z - zc) < 9)  # grey roof right next to the road
    _apply(reg, [road], [house])
    assert road.width <= 3 + 3  # 3 m up to the wall on one side, the photo's 9 m edge does not count


def test_routes():
    r = [_road(0, 10, 0, name="A", osm_id=1), _road(10, 20, 0, name="A", osm_id=2),  # same name: one route
         _road(30, 40, 0, osm_id=3), _road(40, 50, 0, osm_id=4),  # unnamed, one continues the other
         _road(60, 70, 0, osm_id=5), _road(70, 80, 0, osm_id=6), _road(70, 70.0001, 10, osm_id=7),  # T junction
         _road(90, 100, 0, osm_id=8), _road(100, 110, 0, osm_id=9, kind="tertiary"),  # other kind
         _road(120, 130, 0, osm_id=10, surface="dirt")]  # not paved
    r[6].line = LineString([(70, 0), (70, 10)])
    groups = sorted(sorted(g) for g in roadwidth.routes(r))
    assert groups == [[0, 1], [2, 3], [4], [5], [6], [7], [8]]


def test_tiles_draw_the_route_width_everywhere(monkeypatch):
    reg, tx, tz, zc = _region()
    params = P.resolve({"vegetation": {"density": 0.0, "plants": 0.0}}, "satoyama")
    f = osm.Features()
    f.roads.append(_road(tx - 60, tx + TILE + 60, zc))
    _photo(monkeypatch, reg, lambda x, z: np.abs(z - zc) < np.where(x < tx + TILE // 2, 3, 5))
    _apply(reg, f.roads)
    ctx = generate.Context(reg, params, None, FlatDEM())
    osm.finish(f, reg, params, ctx.ground_at)
    ctx.index = osm.Index(f)
    _, _, top_b = generate.build_tile(tx, tz, ctx)
    w = [int((top_b[x] == ID["gray_concrete"]).sum()) for x in (20, TILE // 2, TILE - 20)]
    assert len(set(w)) == 1 and 7 <= w[0] <= 9


def test_photo_tiles_only_inside_the_region():
    r = Region((35.0, 139.0, 35.005, 139.005), scale=1.0)
    far = osm.Road(LineString([(r.X1 + 5000, 0), (r.X1 + 6000, 0)]), 4, "asphalt", 4, False, False, 1)
    near = osm.Road(LineString([(r.X0 + 10, r.Z0 + 10), (r.X0 + 200, r.Z0 + 10)]), 4, "asphalt", 4, False, False, 2)
    dirt = osm.Road(LineString([(r.X0 + 10, r.Z0 + 100), (r.X0 + 200, r.Z0 + 100)]), 3, "dirt", 2, False, False, 3)
    assert pavement.road_tiles([far, dirt], r, 18, 6) == []
    tiles = pavement.road_tiles([near], r, 18, 6)
    assert 0 < len(tiles) <= 6


def test_photo_classes_become_patches_not_speckle():
    rng = np.random.default_rng(1)
    cls = np.where(rng.random((generate.W, generate.W)) < 0.2, aerial.FIELD, aerial.GRASS).astype(np.uint8)
    cls[:40] = 0  # unknown stays unknown
    out = generate._patches(cls, 1.0)
    assert (out[:40] == 0).all()
    assert (out[40:] == aerial.FIELD).mean() < 0.01


def test_photo_grey_near_buildings_is_not_concrete(monkeypatch):
    reg, tx, tz, zc = _region()
    params = P.resolve({"vegetation": {"density": 0.0, "plants": 0.0}}, "satoyama")
    f = osm.Features()
    f.buildings.append(osm.Building(box(tx + TILE // 2 - 10, zc + 4, tx + TILE // 2 + 10, zc + 12), 9,
                                    {"building": "house"}))
    ctx = generate.Context(reg, params, None, FlatDEM())
    osm.finish(f, reg, params, ctx.ground_at)
    ctx.index = osm.Index(f)
    ctx.aerial = {"src": "gsi", "z": 16}
    monkeypatch.setattr(aerial, "sample", lambda src, z, lat, lon, fetch=False: np.full(np.shape(lat), aerial.BUILT, np.uint8))
    _, _, top_b = generate.build_tile(tx, tz, ctx)
    assert not (top_b == ID["light_gray_concrete"]).any()
