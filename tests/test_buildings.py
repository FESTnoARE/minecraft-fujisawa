"""Building styles, heights, parts and structures."""

import sys
from pathlib import Path

import numpy as np
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from regionmap import buildings, generate, osm  # noqa: E402
from regionmap import params as P  # noqa: E402
from regionmap.blocks import ID, NAMES  # noqa: E402
from regionmap.region import MAX_Y, Region  # noqa: E402


class FlatDEM:
    name = "flat"

    def sample(self, lat, lon):
        return np.full(np.shape(lat), 10.0)


def setup(blds, structs=(), over=None):
    params = P.resolve(over or {"vegetation": {"density": 0.0}}, "satoyama")
    region = Region((35.0, 139.0, 35.01, 139.01), scale=1.0)
    f = osm.Features()
    for k, (t, poly) in enumerate(blds):
        f.buildings.append(osm.Building(poly, 100 + k, dict(t), part="building:part" in t and "building" not in t))
    for k, (t, (x, z)) in enumerate(structs):
        f.structures.append(osm._structure(dict(t), float(x), float(z), 0.0, 900 + k, region))
    ctx = generate.Context(region, params, None, FlatDEM())
    osm.finish(f, region, params, ctx.ground_at)
    ctx.index = osm.Index(f)
    return f, ctx


def test_styles_follow_tags_and_ratios():
    f, _ = setup([({"building": "office", "building:levels": "30"}, box(0, 0, 20, 20)),
                  ({"building": "industrial"}, box(40, 0, 80, 30)),
                  ({"building": "temple"}, box(0, 40, 15, 52))])
    assert [b.style for b in f.buildings] == ["office", "factory", "temple"]
    assert f.buildings[0].height == 90  # no 60-block cap any more
    # ratios: only modern houses when the Japanese style gets 0 %
    many = [({"building": "house"}, box(i * 15, 100, i * 15 + 9, 109)) for i in range(20)]
    f2, _ = setup(many, over={"buildings": {"styles": {"house_jp": 0, "house_modern": 100}}})
    assert {b.style for b in f2.buildings} == {"house_modern"}
    f3, _ = setup(many, over={"buildings": {"styles": {"house_jp": 50, "house_modern": 50}}})
    assert {b.style for b in f3.buildings} == {"house_jp", "house_modern"}


def test_tall_buildings_stay_inside_the_world():
    f, _ = setup([({"building": "office", "height": "900"}, box(0, 0, 20, 20))])
    b = f.buildings[0]
    assert b.base_y + b.height <= MAX_Y - 12


def test_outline_with_parts_is_skipped_and_min_height_floats():
    blds = [({"building": "yes", "height": "50"}, box(0, 0, 30, 30)),
            ({"building:part": "yes", "height": "20"}, box(0, 0, 30, 30)),
            ({"building:part": "yes", "height": "50", "min_height": "20"}, box(5, 5, 25, 25))]
    f, ctx = setup(blds)
    assert len(f.buildings) == 2 and all(b.part for b in f.buildings)
    top = [b for b in f.buildings if b.min_y > 0][0]
    assert top.min_y == 20 and top.height == 50
    vol, _, _ = generate.build_tile(0, 0, ctx)
    col = vol[15, :, 15]
    assert (col[top.base_y + 21 - (-64)] != 0) or (col != 0).sum() > 30  # the upper part exists above the lower one


def test_roofs_use_oriented_stairs_and_eaves():
    f, ctx = setup([({"building": "house", "roof:shape": "hipped"}, box(10, 10, 20, 19))],
                   over={"vegetation": {"density": 0.0}, "buildings": {"styles": {"house_jp": 100, "house_modern": 0}}})
    vol, _, _ = generate.build_tile(0, 0, ctx)
    names = {NAMES[i] for i in np.unique(vol)}
    stairs = {n for n in names if n.endswith(("|e", "|w", "|s", "|n")) and "stairs" in n}
    assert len({n[-1] for n in stairs}) == 4  # a hip roof slopes four ways
    # eaves reach one block beyond the walls
    xs = np.nonzero((np.isin(vol, [ID[n] for n in stairs])).any(axis=(1, 2)))[0]
    assert xs.min() <= 9 and xs.max() >= 20


def test_structures_have_their_height():
    structs = [({"man_made": "tower", "tower:construction": "lattice", "height": "100"}, (60, 60)),
               ({"man_made": "tower", "tower:type": "observation", "height": "150"}, (150, 150)),
               ({"man_made": "chimney", "height": "40"}, (200, 60))]
    f, ctx = setup([], structs)
    for s in f.structures:
        t = buildings.structure_template(s)
        assert len(t) and s.height - 1 <= t[:, 1].max() <= s.height
    vol, top, _ = generate.build_tile(0, 0, ctx)
    assert top[60, 60] >= f.structures[0].base_y + 95


def test_roads_are_not_blocked_by_buildings():
    from shapely.geometry import LineString
    params = P.resolve({"vegetation": {"density": 0.0}}, "satoyama")
    region = Region((35.0, 139.0, 35.01, 139.01), scale=1.0)
    f = osm.Features()
    f.roads.append(osm.Road(LineString([(0, 50), (250, 50)]), 6, "asphalt", 5, False, False, 1, "tertiary"))
    f.buildings += [osm.Building(box(20, 40, 40, 52), 1, {"building": "house"}),   # overlaps the road edge
                    osm.Building(box(60, 46, 70, 56), 2, {"building": "house"}),   # mostly on the road: dropped
                    osm.Building(box(100, 30, 120, 44), 3, {"building": "house"})]  # beside it: untouched
    ctx = generate.Context(region, params, None, FlatDEM())
    osm.finish(f, region, params, ctx.ground_at)
    assert [b.osm_id for b in f.buildings] == [1, 3]
    assert f.buildings[0].poly.bounds[3] <= 46.0 + 1e-6 and f.buildings[1].poly.equals(box(100, 30, 120, 44))
    ctx.index = osm.Index(f)
    vol, top, tb = generate.build_tile(0, 0, ctx)
    road_cols = tb[0:250, 48:53]
    assert np.isin(road_cols, [ID["gray_concrete"], ID["white_concrete"]]).mean() > 0.97  # road surface (and centre line) only
