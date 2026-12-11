import numpy as np
import pytest

from regionmap.region import TILE, AxisWarp, Landmark, Region, VerticalMap

BBOX = (38.775, 141.265, 38.915, 141.430)


@pytest.mark.parametrize("proj", ["equirect", "tmerc"])
def test_projection_roundtrip(proj):
    r = Region(bbox=BBOX, projection=proj)
    lat = np.linspace(BBOX[0], BBOX[2], 9)
    lon = np.linspace(BBOX[1], BBOX[3], 9)
    x, z = r.to_block(lat, lon)
    lat2, lon2 = r.to_latlon(x, z)
    assert np.allclose(lat, lat2, atol=1e-9) and np.allclose(lon, lon2, atol=1e-9)
    # origin maps to block 0,0; north is -z, east is +x
    x0, z0 = r.to_block(r.lat0, r.lon0)
    assert abs(x0) < 1e-6 and abs(z0) < 1e-6
    xn, zn = r.to_block(r.lat0 + 0.01, r.lon0)
    xe, ze = r.to_block(r.lat0, r.lon0 + 0.01)
    assert zn < 0 and xe > 0


def test_bounds_tile_aligned_and_cover_bbox():
    r = Region(bbox=BBOX)
    for v in (r.X0, r.X1, r.Z0, r.Z1):
        assert v % TILE == 0
    x, z = r.to_block(np.array([BBOX[0], BBOX[2]]), np.array([BBOX[1], BBOX[3]]))
    assert r.X0 <= x.min() and x.max() <= r.X1 and r.Z0 <= z.min() and z.max() <= r.Z1


def test_scale_divides_blocks():
    a = Region(bbox=BBOX, scale=1.0)
    b = Region(bbox=BBOX, scale=10.0)
    xa, _ = a.to_block(BBOX[0], BBOX[3])
    xb, _ = b.to_block(BBOX[0], BBOX[3])
    assert np.isclose(xa / 10, xb)


def test_axis_warp_monotonic_and_invertible():
    w = AxisWarp(-5000, 5000, [(-200, 300), (1500, 1800)], compress=4, blend=100)
    m = np.linspace(-6000, 6000, 2001)
    f = w.fwd(m)
    assert (np.diff(f) > 0).all()
    assert np.allclose(w.inv(f), m, atol=1e-6)
    assert abs(w.fwd(0.0)) < 1e-9
    # true scale inside a band, compressed far outside
    assert np.isclose(w.local(50.0), 1.0)
    assert np.isclose(w.local(-3000.0), 0.25)


def test_landmarks_shrink_map_and_keep_scale_inside():
    plain = Region(bbox=BBOX, projection="equirect")
    lm = Landmark("centre", (38.855, 141.345, 38.870, 141.360))
    warped = Region(bbox=BBOX, projection="equirect", landmarks=[lm], compress=4)
    assert warped.size_blocks[0] < plain.size_blocks[0] * 0.6
    cx, cz = warped.to_block(38.8625, 141.3525)
    assert np.isclose(warped.local_scale(cx, cz), 1.0, atol=1e-6)
    lat, lon = warped.to_latlon(cx, cz)
    assert np.isclose(lat, 38.8625) and np.isclose(lon, 141.3525)


def test_vertical_auto():
    v = VerticalMap.auto(10.0, 482.0)
    e = np.linspace(-50, 2000, 5001)
    y = v.y(e)
    assert (np.diff(y) > 0).all()
    assert np.isclose(v.y(482.0), v.top_y, atol=1e-6)
    assert np.isclose(v.y(110.0) - v.y(10.0), 100.0)  # true scale low down
    # the hand-tuned Fujisawa settings are what auto produces
    assert np.isclose(v.knee_lo, 130.05, atol=0.1) and np.isclose(v.upper_m_per_block, 1.635, atol=0.01)


def test_vertical_auto_linear_when_it_fits():
    v = VerticalMap.auto(0.0, 200.0)
    assert np.isclose(v.y(200.0) - v.y(0.0), 200.0)


def test_region_dict_roundtrip():
    r = Region(bbox=BBOX, scale=2.0, landmarks=[Landmark("a", (38.85, 141.34, 38.86, 141.35))],
               vertical=VerticalMap.auto(10, 482))
    r2 = Region.from_dict(r.to_dict())
    assert (r2.X0, r2.X1, r2.Z0, r2.Z1) == (r.X0, r.X1, r.Z0, r.Z1)
    assert np.isclose(r2.elev_to_y(300), r.elev_to_y(300))


def test_rejects_huge_or_bad_regions():
    with pytest.raises(ValueError):
        Region(bbox=(30.0, 130.0, 40.0, 145.0))  # > 500 km
    with pytest.raises(ValueError):
        Region(bbox=(38.9, 141.3, 38.8, 141.4))  # south > north
    r = Region(bbox=BBOX)
    assert r.tile_count() == len(r.tiles())


def test_scale_in_tenth_metre_steps():
    for s in (0.1, 0.3, 0.7, 1.2, 2.5):
        r = Region((38.86, 141.34, 38.861, 141.341), scale=s)
        w, h = r.size_blocks
        assert w > 0 and h > 0
        x, z = r.to_block(np.array([38.8605, 38.8605]), np.array([141.3405, 141.3405 + 10 / 86700]))
        assert abs(float(x[1] - x[0]) * s - 10) < 0.2  # 10 m east = 10 / s blocks
    with pytest.raises(ValueError):
        Region((38.86, 141.34, 38.861, 141.341), scale=0.05)
