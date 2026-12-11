"""Area maps cut to a drawn polygon / freehand outline."""

import numpy as np
import pytest

from regionmap import generate, osm
from regionmap import params as P
from regionmap.blocks import ID
from regionmap.region import TILE, Region

# a triangle about 2 x 2 km (south-west corner, south-east corner, north-west corner)
TRI = [[35.0, 139.0], [35.0, 139.022], [35.018, 139.0]]


class FlatDEM:
    name = "flat"

    def sample(self, lat, lon):
        return np.full(np.shape(lat), 10.0)


def test_shape_sets_bbox_and_round_trips():
    r = Region.from_dict({"bbox": [0, 0, 1, 1], "shape": TRI, "outside": "sea", "scale": 2.0})
    assert r.bbox == (35.0, 139.0, 35.018, 139.022)
    r2 = Region.from_dict(r.to_dict())
    assert r2.shape == r.shape and r2.outside == "sea"
    assert "shape" not in Region((35.0, 139.0, 35.01, 139.01)).to_dict()


def test_only_tiles_touching_the_shape():
    r = Region.from_dict({"bbox": [0, 0, 1, 1], "shape": TRI, "scale": 1.0})
    full = Region((35.0, 139.0, 35.018, 139.022), scale=1.0)
    assert r.tile_count() < full.tile_count() * 0.7  # roughly half of the box
    x, z = r.to_block(np.array([35.018]), np.array([139.022]))  # north-east corner: outside
    assert not r.in_shape(x - 3, z + 3)[0]
    sx, sz = r.default_spawn()
    assert r.in_shape(sx, sz)
    assert all(t in full.tiles() for t in r.tiles())


def test_bad_shapes_are_rejected():
    with pytest.raises(ValueError):
        Region.from_dict({"bbox": [0, 0, 1, 1], "shape": [[35, 139], [35.01, 139.01]]})
    with pytest.raises(ValueError):
        Region.from_dict({"bbox": [0, 0, 1, 1], "shape": TRI, "outside": "lava"})


def test_freehand_figure_eight_is_made_valid():
    eight = [[35.0, 139.0], [35.01, 139.01], [35.0, 139.01], [35.01, 139.0]]  # crosses itself
    r = Region.from_dict({"bbox": [0, 0, 1, 1], "shape": eight, "scale": 2.0})
    assert r.shape_xz.is_valid and r.shape_xz.area > 0


@pytest.mark.parametrize("outside", ["flat", "sea"])
def test_columns_outside_the_shape_are_cut(outside):
    params = P.resolve({"vegetation": {"density": 0.0}}, "satoyama")
    r = Region.from_dict({"bbox": [0, 0, 1, 1], "shape": TRI, "scale": 4.0, "outside": outside})
    ctx = generate.Context(r, params, None, FlatDEM())
    f = osm.Features()
    osm.finish(f, r, params, ctx.ground_at)
    ctx.index = osm.Index(f)
    # the tile at the north-east end of the hypotenuse: partly inside
    x, z = r.to_block(np.array([35.009]), np.array([139.011]))
    tx, tz = int(x[0] // TILE) * TILE, int(z[0] // TILE) * TILE
    assert (tx, tz) in r.tiles()
    vol, top_y, top_b = generate.build_tile(tx, tz, ctx)
    cx = tx + np.arange(TILE)[:, None] + 0.5
    cz = tz + np.arange(TILE)[None, :] + 0.5
    inside = r.in_shape(cx, cz)
    assert inside.any() and (~inside).any()
    if outside == "flat":
        assert (top_y[~inside] == -61).all() and (top_b[~inside] == ID["grass_block"]).all()
    else:
        sea_y = int(params["terrain"]["sea_y"])
        assert (top_y[~inside] == sea_y).all() and (top_b[~inside] == ID["water"]).all()
    assert (top_y[inside] > -61).mean() > 0.9  # the real terrain stays inside
