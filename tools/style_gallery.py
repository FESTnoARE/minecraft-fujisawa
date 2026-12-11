"""Isometric gallery of the building styles and structures on flat ground (no data needed).

  python tools/style_gallery.py -o gallery.png [--px 5]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regionmap import generate, osm  # noqa: E402
from regionmap import params as P  # noqa: E402
from regionmap.region import Region  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iso_view import iso  # noqa: E402


class FlatDEM:
    name = "flat"

    def sample(self, lat, lon):
        return np.full(np.shape(lat), 10.0)


SAMPLES = [  # (tags, footprint)
    ({"building": "house"}, box(10, 10, 20, 19)),
    ({"building": "house", "roof:shape": "gabled"}, box(28, 10, 39, 18)),
    ({"building": "detached", "building:levels": "2"}, box(48, 10, 57, 20)),
    ({"building": "apartments", "building:levels": "6"}, box(66, 8, 96, 20)),
    ({"building": "office", "building:levels": "18"}, box(10, 40, 30, 60)),
    ({"building": "office", "building:levels": "40"}, box(40, 40, 58, 58)),
    ({"building": "retail", "building:levels": "3"}, box(66, 40, 90, 54)),
    ({"building": "industrial"}, box(10, 75, 48, 100)),
    ({"building": "school", "building:levels": "3"}, box(56, 72, 96, 86)),
    ({"building": "temple", "amenity": "place_of_worship"}, box(56, 92, 74, 106)),
    ({"building": "greenhouse"}, box(80, 94, 96, 104)),
]
STRUCTURES = [
    ({"man_made": "tower", "tower:type": "communication", "tower:construction": "lattice", "height": "120"}, (120, 30)),
    ({"man_made": "tower", "tower:type": "observation", "tower:construction": "freestanding", "height": "150"}, (125, 85)),
    ({"man_made": "chimney", "height": "45"}, (108, 112)),
    ({"man_made": "water_tower", "height": "22"}, (100, 120)),
    ({"man_made": "mast", "height": "50"}, (115, 120)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--px", type=int, default=4)
    ap.add_argument("--preset", default="satoyama")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Z0", "X1", "Z1"), default=(0, 0, 136, 136))
    ap.add_argument("--from", dest="view", default="se")
    a = ap.parse_args()
    params = P.resolve({"vegetation": {"density": 0.0, "plants": 0.0}, "landuse_infer": {"enabled": False}}, a.preset)
    region = Region((35.0, 139.0, 35.01, 139.01), scale=1.0)
    region.X0, region.Z0, region.X1, region.Z1 = 0, 0, 256, 256  # gallery coordinates
    f = osm.Features()
    for k, (t, poly) in enumerate(SAMPLES):
        f.buildings.append(osm.Building(poly, 1000 + k, dict(t)))
    for k, (t, (x, z)) in enumerate(STRUCTURES):
        f.structures.append(osm._structure(dict(t), float(x), float(z), 0.0, 2000 + k, region))
    ctx = generate.Context(region, params, None, FlatDEM())
    osm.finish(f, region, params, ctx.ground_at)
    for b in f.buildings:
        print(f"{b.tags.get('building'):12s} -> {b.style:13s} levels {b.levels:2d} height {b.height:3d} roof {b.roof_shape}/{b.roof}")
    ctx.index = osm.Index(f)
    vol, top, _ = generate.build_tile(0, 0, ctx)
    x0, z0, x1, z1 = a.crop
    vol, top = vol[x0:x1, :, z0:z1], top[x0:x1, z0:z1]
    lo = int(top.min()) - 1 + 64
    hi = int(top.max()) + 66
    Image.fromarray(iso(vol[:, lo:hi, :], a.px, a.view)).save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
