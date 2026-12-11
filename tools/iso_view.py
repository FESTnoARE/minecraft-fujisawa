"""Isometric picture of a generated tile (or part of it), to look at buildings and towers.

  python tools/iso_view.py data/jobs/<job> TX TZ -o out.png [--crop X0 Z0 SIZE] [--px 3] [--from se|sw|ne|nw]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regionmap import generate, osm, pipeline  # noqa: E402
from regionmap.blocks import AIR, COLORS  # noqa: E402


def iso(vol, px=3, view="se"):
    """vol[x, y, z] -> RGB image: true isometric cube faces (top, east, south) drawn back to front."""
    from PIL import ImageDraw

    from regionmap.blocks import NAMES
    if view in ("sw", "nw"):
        vol = vol[::-1]
    if view in ("ne", "nw"):
        vol = vol[:, :, ::-1]
    nx, ny, nz = vol.shape
    solid = vol != AIR
    X, Y, Z = np.nonzero(solid)
    ids = vol[X, Y, Z]

    def free(dx, dy, dz):
        x2, y2, z2 = X + dx, Y + dy, Z + dz
        ok = (x2 < nx) & (y2 < ny) & (z2 < nz)
        out = np.ones(X.shape, dtype=bool)
        out[ok] = ~solid[x2[ok], y2[ok], z2[ok]]
        return out

    ft, fe, fs = free(0, 1, 0), free(1, 0, 0), free(0, 0, 1)
    vis = ft | fe | fs
    X, Y, Z, ids, ft, fe, fs = X[vis], Y[vis], Z[vis], ids[vis], ft[vis], fe[vis], fs[vis]
    order = np.lexsort((Y, X + Z))  # back to front, bottom to top
    a = px

    def P(x, y, z):
        return ((x - z) * a, (x + z) * a / 2 - y * a)

    us = [P(x, y, z) for x, y, z in ((0, 0, nz), (nx, 0, 0), (0, ny, 0), (nx, ny, nz), (0, ny, nz), (nx, ny, 0))]
    umin = min(u[0] for u in us) - 2 * a
    vmin = min(u[1] for u in us) - 2 * a
    W = int(max(u[0] for u in us) - umin + 4 * a)
    H = int(max(u[1] for u in us) - vmin + 4 * a)
    img = Image.new("RGB", (W, H), (235, 240, 245))
    d = ImageDraw.Draw(img)
    lut = np.array(COLORS, dtype=np.float32)
    half = np.array(["slab|bottom" in n for n in NAMES])
    for i in order:
        x, y, z = int(X[i]), int(Y[i]), int(Z[i])
        c = lut[ids[i]]
        h = 0.5 if half[ids[i]] else 1.0

        def poly(pts, k):
            d.polygon([(u - umin, v - vmin) for u, v in (P(*q) for q in pts)], fill=tuple((c * k).clip(0, 255).astype(int)))
        if fs[i]:
            poly([(x, y, z + 1), (x + 1, y, z + 1), (x + 1, y + h, z + 1), (x, y + h, z + 1)], 0.62)
        if fe[i]:
            poly([(x + 1, y, z), (x + 1, y, z + 1), (x + 1, y + h, z + 1), (x + 1, y + h, z)], 0.8)
        if ft[i] or h < 1:
            poly([(x, y + h, z), (x + 1, y + h, z), (x + 1, y + h, z + 1), (x, y + h, z + 1)], 1.0)
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("tx", type=int)
    ap.add_argument("tz", type=int)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--crop", type=int, nargs=3, metavar=("X0", "Z0", "SIZE"))
    ap.add_argument("--px", type=int, default=3)
    ap.add_argument("--from", dest="view", default="se")
    ap.add_argument("--ymin", type=int, default=None, help="drop everything below this y (default: lowest ground - 2)")
    a = ap.parse_args()
    job = Path(a.job)
    pipeline._init(json.loads((job / "project.json").read_text(encoding="utf-8")), str(job / "features.pkl"))
    ctx = pipeline._CTX
    if not getattr(ctx.index.f, "water_level", None):
        osm._water_levels(ctx.index.f, ctx.ground_at)
    vol, top, _ = generate.build_tile(a.tx, a.tz, ctx)
    if a.crop:
        x0, z0, n = a.crop
        vol, top = vol[x0:x0 + n, :, z0:z0 + n], top[x0:x0 + n, z0:z0 + n]
    from regionmap.region import MIN_Y
    lo = (a.ymin if a.ymin is not None else int(top.min()) - 2) - MIN_Y
    hi = int(top.max()) - MIN_Y + 2
    sub = vol[:, max(0, lo):hi, :]
    Image.fromarray(iso(sub, a.px, a.view)).save(a.out)
    print("saved", a.out, sub.shape)


if __name__ == "__main__":
    main()
