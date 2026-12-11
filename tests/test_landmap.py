"""Landmark maps: layout, coordinates, synthesised terrain between landmarks, roads."""

import numpy as np
import pytest
from shapely.geometry import LineString

from regionmap import generate, landmap, osm
from regionmap import params as P
from regionmap.region import Landmark, Region, VerticalMap

# Three places in Iwate: Fujisawa centre, Ichinoseki station, Hiraizumi (km apart in reality)
LMS = [Landmark("藤沢", (38.858, 141.343, 38.870, 141.360)),
       Landmark("一関駅", (38.920, 141.120, 38.930, 141.135)),
       Landmark("平泉", (38.985, 141.105, 38.995, 141.120))]


class FakeDEM:
    name = "fake"

    def sample(self, lat, lon):
        lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        e = 80 + 40 * np.sin(lat * 900) + 30 * np.cos(lon * 700) + (lon - 141.1) * 800
        return np.where(lon > 141.358, np.nan, e)  # "sea" on the east edge of Fujisawa


def region(**kw):
    return landmap.LandmarkRegion(LMS, scale=kw.pop("scale", 1.0), gap_m=kw.pop("gap_m", 300),
                                  blend_m=kw.pop("blend_m", 100), vertical=VerticalMap(base_elev=0), **kw)


def rect_dist(a, b):
    gx, gz = landmap._rect_gap(a, b)
    return np.hypot(max(gx, 0), max(gz, 0))


def test_layout_keeps_gap_and_direction():
    r = region()
    vs = r.views()
    assert len(vs) == 3
    for i in range(3):
        for j in range(i + 1, 3):
            assert rect_dist(vs[i].rect(), vs[j].rect()) >= r.gap - 1  # nothing overlaps or touches
    # every landmark keeps its real size
    for v, lm in zip(vs, LMS):
        assert abs(v.w - (lm.bbox[3] - lm.bbox[1]) * 111320 * np.cos(np.radians(38.86))) < 30
    # Ichinoseki is west of Fujisawa and north of it; Hiraizumi is north of Ichinoseki
    f, i, h = [((v.X0 + v.X1) / 2, (v.Z0 + v.Z1) / 2) for v in vs]
    assert i[0] < f[0] and i[1] < f[1] and h[1] < i[1]
    # far smaller than the real extent (~25 km)
    assert max(r.size_blocks) < 6000
    assert sorted(map(tuple, r.links)) == [(0, 1), (1, 2)]  # chain, no edge "through" Ichinoseki


def test_close_landmarks_are_merged():
    lms = [Landmark("a", (38.860, 141.340, 38.865, 141.345)), Landmark("b", (38.860, 141.347, 38.865, 141.352))]
    r = landmap.LandmarkRegion(lms, gap_m=300)
    assert len(r.views()) == 1 and r.layout_dict()["merged"] == [["a", "b"]]


def test_coordinates_roundtrip_inside_landmarks():
    r = region()
    for v, lm in zip(r.views(), LMS):
        s, w, n, e = lm.bbox
        lat = np.array([s + 0.002, n - 0.002, (s + n) / 2])
        lon = np.array([w + 0.002, e - 0.002, (w + e) / 2])
        x, z = r.to_block(lat, lon)
        assert np.all((x >= v.X0) & (x <= v.X1) & (z >= v.Z0) & (z <= v.Z1))
        la, lo = r.to_latlon(x, z)
        assert np.allclose(la, lat, atol=1e-7) and np.allclose(lo, lon, atol=1e-7)
    # north is up (-z) inside a landmark: 1 block = 1 m
    x0, z0 = r.to_block(38.864, 141.35)
    x1, z1 = r.to_block(38.864 + 100 / 111000, 141.35)
    assert abs(float(x1 - x0)) < 0.5 and abs(float(z0 - z1) - 100) < 1.5


def test_region_dict_roundtrip_and_dispatch():
    r = region()
    d = r.to_dict()
    r2 = Region.from_dict(d)
    assert r2.mode == "landmarks" and r2.coord_key() == r.coord_key()
    assert [v.rect() for v in r2.views()] == [v.rect() for v in r.views()]
    assert Region.from_dict({"bbox": [38.85, 141.34, 38.87, 141.36]}).mode == "area"


def test_terrain_is_real_inside_and_continuous_outside():
    r = region()
    dem = FakeDEM()
    field = landmap.build_field(r, dem)
    v = r.views()[1]
    # inside: exactly the real elevation
    xs = np.linspace(v.X0 + 1, v.X1 - 1, 50)
    zs = np.full_like(xs, (v.Z0 + v.Z1) / 2)
    lat, lon = v.to_latlon(xs, zs)
    assert np.allclose(r.elevation(xs, zs, dem, field), dem.sample(lat, lon))
    # along a line from the landmark out into the connecting land: no jumps
    xs = np.arange(v.X1 - 50, v.X1 + r.gap, 1.0)
    e = r.elevation(xs, np.full_like(xs, (v.Z0 + v.Z1) / 2), dem, field)
    assert np.all(np.isfinite(e))
    assert np.max(np.abs(np.diff(e))) < 3.0
    # the whole world: within the range of the landmarks' terrain (+ small margin below)
    X, Z = np.meshgrid(np.linspace(r.X0, r.X1, 80), np.linspace(r.Z0, r.Z1, 80), indexing="ij")
    E = r.elevation(X, Z, dem, field)
    assert E.min() >= field["lo"] - 10.5 and E.max() <= field["hi"] + 1e-6
    # deterministic, independent of the query window
    a = r.elevation(np.array([r.X0 + 10.5]), np.array([r.Z0 + 10.5]), dem, field)
    b = r.elevation(X, Z, dem, field)
    c = r.elevation(np.array([r.X0 + 10.5, 0.0]), np.array([r.Z0 + 10.5, 0.0]), dem, field)
    assert a[0] == c[0] and b.shape == X.shape


def test_pull_push_fills_smoothly():
    v = np.zeros((40, 40))
    w = np.zeros((40, 40))
    v[:, :5], w[:, :5] = 10.0, 1.0
    v[:, -5:], w[:, -5:] = 30.0, 1.0
    f = landmap.pull_push(v, w)
    assert np.allclose(f[:, :5], 10) and np.allclose(f[:, -5:], 30)
    mid = f[20]
    assert 10 <= mid.min() and mid.max() <= 30 and np.all(np.diff(mid[5:-5]) >= -1e-6)


def test_clip_features_and_connecting_roads():
    r = region()
    params = P.resolve(None, "satoyama")
    vs = r.views()
    f = osm.Features()
    a = vs[0]
    # a road that runs out of Fujisawa's west edge
    f.roads.append(osm.Road(LineString([((a.X0 + a.X1) / 2, (a.Z0 + a.Z1) / 2), (a.X0 - 400, (a.Z0 + a.Z1) / 2)]),
                            6, "asphalt", 6, False, False, 1, "secondary"))
    clipped = landmap.clip_features(f, a.rect())
    assert len(clipped.roads) == 1 and clipped.roads[0].line.bounds[0] >= a.X0 - 1e-6
    ctx = generate.Context(r, params, None, FakeDEM(), landmap.build_field(r, FakeDEM()))
    n = landmap.connect_roads(clipped, r, params, ctx.ground_at)
    assert n >= 2
    links = [rd for rd in clipped.roads if rd.kind == "connector"]
    # the Fujisawa end of the link towards Ichinoseki starts at the real road's end on the west edge
    starts = [np.array(rd.line.coords[0]) for rd in links] + [np.array(rd.line.coords[-1]) for rd in links]
    assert min(np.hypot(*(p - np.array([a.X0, (a.Z0 + a.Z1) / 2]))) for p in starts) < 1.0
    # connecting roads never cross into a landmark
    for rd in links:
        c = np.array(rd.line.coords)
        for v in vs:
            deep = (c[:, 0] > v.X0 + 1.5) & (c[:, 0] < v.X1 - 1.5) & (c[:, 1] > v.Z0 + 1.5) & (c[:, 1] < v.Z1 - 1.5)
            assert not deep.any()


def test_build_tile_between_landmarks():
    r = region()
    params = P.resolve(None, "satoyama")
    dem = FakeDEM()
    field = landmap.build_field(r, dem)
    ctx = generate.Context(r, params, osm.Index(osm.Features()), dem, field)
    # a tile that touches a landmark edge and the land next to it
    v = r.views()[1]
    tx, tz = (v.X1 // 256) * 256, (v.Z0 // 256) * 256
    vol, top, _ = generate.build_tile(tx, tz, ctx)
    assert vol.shape == (256, 384, 256)
    g = ctx.ground(tx - 64, tz, 384, 256)  # ground across the landmark's east edge
    assert np.abs(np.diff(g, axis=0)).max() < 2.5  # no cliff at the border


@pytest.mark.parametrize("n", [1, 2, 5])
def test_layout_any_count(n):
    rng = np.random.default_rng(n)
    sizes = rng.integers(200, 900, size=(n, 2))
    centres = rng.uniform(-30000, 30000, size=(n, 2))
    p, edges = landmap.layout(sizes, centres, 100)
    for i in range(n):
        for j in range(i + 1, n):
            need = (sizes[i] + sizes[j]) / 2 + 100 - np.abs(p[j] - p[i])
            assert not (need[0] > 1e-3 and need[1] > 1e-3)


def test_overlap_layout_and_territories():
    r = region(overlap_pct=25)
    vs = r.views()
    ov = r.overlaps()
    assert sorted((i, j) for i, j, _ in ov) == [(0, 1), (1, 2)]  # linked neighbours overlap
    for i, j, (x0, z0, x1, z1) in ov:
        # the tolerance is the most they overlap along the axis that separates them
        lim = [0.25 * min(vs[i].w, vs[j].w), 0.25 * min(vs[i].h, vs[j].h)]
        assert x1 - x0 <= lim[0] + 2 or z1 - z0 <= lim[1] + 2
        assert min(x1 - x0, z1 - z0) > 10
    # the unlinked pair keeps the gap
    assert rect_dist(vs[0].rect(), vs[2].rect()) >= r.gap - 1
    # territories partition the union of the rectangles
    from shapely.geometry import box
    from shapely.ops import unary_union
    T = r.territories()
    assert abs(unary_union(T).area - unary_union([box(*v.rect()) for v in vs]).area) < 1
    for a in range(3):
        for b in range(a + 1, 3):
            assert T[a].intersection(T[b]).area < 1
    assert Region.from_dict(r.to_dict()).coord_key() == r.coord_key()


def test_overlap_terrain_crossfades_without_steps():
    r = region(overlap_pct=25)
    dem = FakeDEM()
    field = landmap.build_field(r, dem)
    i, j, (x0, z0, x1, z1) = r.overlaps()[0]
    zc = (z0 + z1) / 2
    if x1 - x0 <= z1 - z0:  # walk across the thin direction of the overlap
        xs = np.arange(x0 - 60, x1 + 60, 1.0)
        zs = np.full_like(xs, zc)
    else:
        zs = np.arange(z0 - 60, z1 + 60, 1.0)
        xs = np.full_like(zs, (x0 + x1) / 2)
    e = r.elevation(xs, zs, dem, field)
    assert np.max(np.abs(np.diff(e))) < 4.0
    # outside the overlap, each landmark is still exactly real
    for v in r.views():
        X, Z = np.meshgrid(np.linspace(v.X0 + 2, v.X1 - 2, 30), np.linspace(v.Z0 + 2, v.Z1 - 2, 30), indexing="ij")
        alone = np.ones(X.shape, dtype=bool)
        for _, _, o in r.overlaps():
            alone &= ~((X >= o[0] - r.blend) & (X <= o[2] + r.blend) & (Z >= o[1] - r.blend) & (Z <= o[3] + r.blend))
        lat, lon = v.to_latlon(X[alone], Z[alone])
        assert alone.sum() > 50
        assert np.allclose(r.elevation(X[alone], Z[alone], dem, field), np.nan_to_num(dem.sample(lat, lon), nan=0.0))


def test_stitch_joins_roads_and_rivers_across_seam():
    r = region(overlap_pct=25)
    params = P.resolve(None, "satoyama")
    i, j, seam = r.seams()[0]
    T = r.territories()
    vi, vj = r.views()[i], r.views()[j]
    ci = np.array([(vi.X0 + vi.X1) / 2, (vi.Z0 + vi.Z1) / 2])
    cj = np.array([(vj.X0 + vj.X1) / 2, (vj.Z0 + vj.Z1) / 2])
    fa, fb = osm.Features(), osm.Features()
    # a road and a stream running from each centre towards the other one, slightly offset
    for f, a, b, off in ((fa, ci, cj, 0.0), (fb, cj, ci, 30.0)):
        line = LineString([a + [0, off], b + [0, off]])
        f.roads.append(osm.Road(line, 4, "asphalt", 5, False, False, 1, "tertiary"))
        f.waterways.append((LineString([a + [0, off + 80], b + [0, off + 80]]), 3, 1))
    fvs = [osm.Features() for _ in r.views()]
    fvs[i], fvs[j] = landmap.clip_features(fa, T[i]), landmap.clip_features(fb, T[j])
    nr, nw = landmap.stitch(fvs, r, params)
    assert nr == 1 and nw == 1
    roads = [x.line for x in fvs[i].roads + fvs[j].roads]
    from shapely.ops import linemerge, unary_union
    merged = linemerge(unary_union(roads))
    assert merged.geom_type == "LineString"  # one continuous road from centre to centre
    rivers = linemerge(unary_union([w[0] for w in fvs[i].waterways + fvs[j].waterways]))
    assert rivers.geom_type == "LineString"


def test_smooth_fill_has_no_step_at_known_edge():
    v = np.zeros((60, 30))
    k = np.zeros((60, 30))
    v[:10], k[:10] = 100.0, 1
    v[-10:], k[-10:] = 20.0, 1
    f = landmap.smooth_fill(v, k)
    d = np.abs(np.diff(f[:, 15]))
    assert d.max() < 4.0 and np.all(np.diff(f[9:51, 15]) <= 1e-6)


def test_hash_has_no_row_bias():
    from regionmap.osm import hash01, stable_hash
    rows = [np.mean([(stable_hash("t", 5, cx, cz) & 0xFFFF) / 65536 <= 0.6 for cx in range(300)]) for cz in range(60)]
    assert np.std(rows) < 0.05  # crc32 alone: ~0.4 (rows of trees)
    h = hash01(1, *np.meshgrid(np.arange(200), np.arange(200), indexing="ij"))
    assert abs(h.mean() - 0.5) < 0.01 and np.std(h.mean(axis=1)) < 0.05


def test_dead_end_roads_continue_outwards():
    r = region()
    params = P.resolve(None, "satoyama")
    v = r.views()[0]
    zc = (v.Z0 + v.Z1) / 2
    f = osm.Features()
    # a road leaving the landmark's east edge, and one running along inside the north edge
    f.roads.append(osm.Road(LineString([(v.X1 - 200, zc), (v.X1, zc)]), 4, "asphalt", 5, False, False, 7, "tertiary"))
    f.roads.append(osm.Road(LineString([(v.X0 + 50, v.Z0 + 20), (v.X0 + 300, v.Z0)]), 3, "asphalt", 4, False, False, 8, "unclassified"))
    joined, tracks = landmap.extend_dead_ends(f, r, params)
    assert joined + tracks == 2
    ext = [x for x in f.roads if x.kind == "track_ext"]
    for x in ext:
        c = np.array(x.line.coords)
        assert not r.inside(c[1:, 0], c[1:, 1]).any() or len(c) < 3  # goes out into the connecting land
        far = c[-1]
        assert v.dist(far[0], far[1]) > 5  # actually leaves the edge (no road along the border)


def test_cedar_has_a_leafy_tip_and_no_bare_layers():
    from regionmap.blocks import ID
    generate._TEMPLATES.clear()
    for h in (6, 10, 16, 22):
        t = generate._tree("cedar", h, 0)
        top = t[t[:, 1] == t[:, 1].max()]
        assert (top[:, 3] == ID["spruce_leaves"]).all()  # the very top is leaves
        logs = t[t[:, 3] == ID["spruce_log"]]
        assert logs[:, 1].max() < t[:, 1].max() - 1  # the trunk ends below the tip
        crown0 = int(h * 0.35)
        for y in range(crown0, h + 2):  # no layer of the crown without leaves
            assert ((t[:, 1] == y) & (t[:, 3] == ID["spruce_leaves"])).any(), (h, y)


def test_field_plots_follow_the_field_and_skip_water():
    from shapely.geometry import Polygon
    from shapely import affinity
    field = affinity.rotate(Polygon([(0, 0), (200, 0), (200, 80), (0, 80)]), 30, origin=(0, 0))
    W_ = generate.W
    gx = np.arange(W_)[:, None] - 20
    gz = np.arange(W_)[None, :] - 20
    farm = np.ones((W_, W_), dtype=bool)
    fid = np.ones((W_, W_), dtype=np.int64)
    ditch, ridge, fallow = generate._field_plots(farm, fid, [field], gx, gz, 1.0)
    # lines run along the field (30 deg), not along the map axes: rows and columns are not uniform
    assert ditch.mean() < 0.06 and ridge.mean() < 0.15
    rows = ditch.mean(axis=0)
    assert rows.max() < 0.5  # an axis-aligned ditch would fill whole rows
    assert 0.03 < fallow.mean() < 0.3


def test_lake_surface_is_flat():
    from shapely.geometry import box
    from regionmap.blocks import ID
    r = region()
    params = P.resolve(None, "satoyama")
    dem = FakeDEM()
    field = landmap.build_field(r, dem)
    v = r.views()[1]
    tx, tz = (v.X0 // 256 + 1) * 256, (v.Z0 // 256 + 1) * 256
    f = osm.Features()
    f.water.append(box(tx + 40, tz + 40, tx + 200, tz + 200))  # a pond on sloping ground
    f.water_river.append(False)
    ctx = generate.Context(r, params, None, dem, field)
    osm._water_levels(f, ctx.ground_at)
    ctx.index = osm.Index(f)
    vol, top, tb = generate.build_tile(tx, tz, ctx)
    w = tb == ID["water"]
    assert w.sum() > 20000
    assert len(np.unique(top[w])) == 1  # one flat surface, no terraces
