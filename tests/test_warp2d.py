"""2-D landmark compression (area maps): no folds, exact landmarks, no long squashed bands."""

import numpy as np
import pytest

from regionmap import warp2d
from regionmap.region import AxisWarp, Landmark, Region

RECTS = [(-3000.0, -500.0, -2000.0, 500.0), (2000.0, -500.0, 3000.0, 500.0), (-300.0, 1500.0, 700.0, 2500.0)]


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return warp2d.Warp2D(-6000, 6000, -6000, 6000, RECTS, 4.0, 100.0)


def test_landmarks_are_exact_translations(w):
    for x0, z0, x1, z1 in RECTS:
        X, Z = np.meshgrid(np.linspace(x0, x1, 9), np.linspace(z0, z1, 9), indexing="ij")
        px, pz = w.fwd(X, Z)
        assert np.allclose(px - X, px[0, 0] - X[0, 0], atol=1e-6)  # true scale, north up
        assert np.allclose(pz - Z, pz[0, 0] - Z[0, 0], atol=1e-6)


def test_no_folds_and_inverse_is_exact(w):
    X, Z = np.meshgrid(np.linspace(w.PX.min(), w.PX.max(), 200), np.linspace(w.PZ.min(), w.PZ.max(), 200), indexing="ij")
    mx, mz = w.inv(X, Z)
    px, pz = w.fwd(mx, mz)
    assert np.hypot(px - X, pz - Z).max() < 0.05
    jx = np.diff(w.PX, axis=0)[:, :-1]
    jz = np.diff(w.PZ, axis=1)[:-1, :]
    cx = np.diff(w.PZ, axis=0)[:, :-1]
    cz = np.diff(w.PX, axis=1)[:-1, :]
    assert (jx * jz - cx * cz).min() > 0


def test_less_squashing_than_axis_warp(w):
    ax = AxisWarp(-6001, 6001, [(r[0], r[2]) for r in RECTS], 4.0, 100.0)
    az = AxisWarp(-6001, 6001, [(r[1], r[3]) for r in RECTS], 4.0, 100.0)
    X, Z = np.meshgrid(np.linspace(-5500, 5500, 300), np.linspace(-5500, 5500, 300), indexing="ij")
    a_axis = np.minimum(ax.local(X), az.local(Z)) / np.maximum(ax.local(X), az.local(Z))
    px, pz = w.fwd(X, Z)
    a_2d = w.metric(px, pz)[1]
    assert np.mean(a_2d < 0.4) < 0.5 * np.mean(a_axis < 0.4)  # far fewer strongly squashed parts
    # and the map is still compressed overall (similar size to the axis warp)
    size_axis = (ax.fwd(5500) - ax.fwd(-5500)) * (az.fwd(5500) - az.fwd(-5500))
    size_2d = (px.max() - px.min()) * (pz.max() - pz.min())
    assert size_2d < 1.6 * size_axis


def test_region_2d_roundtrip_and_old_default():
    lms = [Landmark("a", (38.858, 141.343, 38.866, 141.353)), Landmark("b", (38.830, 141.290, 38.838, 141.300))]
    d = {"bbox": [38.80, 141.26, 38.90, 141.40], "scale": 2.0, "compress": 5.0, "landmarks":
         [{"name": l.name, "bbox": list(l.bbox)} for l in lms]}
    assert Region.from_dict(d).warp == "axis"  # projects / worlds made before keep their coordinates
    r = Region.from_dict({**d, "warp": "2d"})
    assert Region.from_dict(r.to_dict()).coord_key() == r.coord_key()
    assert r.coord_key() != Region.from_dict(d).coord_key()
    lat, lon = np.meshgrid(np.linspace(38.81, 38.89, 40), np.linspace(141.27, 141.39, 40), indexing="ij")
    x, z = r.to_block(lat, lon)
    la, lo = r.to_latlon(x, z)
    x2, z2 = r.to_block(la, lo)
    assert np.hypot(x2 - x, z2 - z).max() < 0.05
    # inside a landmark: 1 block = 2 m in both directions
    x, z = r.to_block(np.array([38.860, 38.860, 38.860 + 200 / 111000]), np.array([141.345, 141.345 + 200 / 86700, 141.345]))
    assert abs(np.hypot(x[1] - x[0], z[1] - z[0]) - 100) < 1.5 and abs(np.hypot(x[2] - x[0], z[2] - z[0]) - 100) < 1.5
    assert float(r.local_scale(x[0], z[0])) == pytest.approx(2.0, rel=0.02)
