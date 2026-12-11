"""The world as a web map: one image tile per generated tile (1 pixel = 1 block, shaded like the
preview), a pyramid of zoomed-out tiles, and the place names - kept in the world folder
(MAP_DIR) for the public map page (app/publicmap.py) and the map wall in the game.

Tile coordinates: zoom ZMAX shows 1 pixel per block; tile (i, j) at that zoom is the generated
tile at block (X0 + 256 i, Z0 + 256 j) of the region. Each zoom out halves the size, down to
zoom 0, where one tile holds the whole map.
"""

import io
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .blocks import COLORS

MAP_DIR = "regionmap_map"  # in the world folder; not exported or backed up (rebuilt by generating)
TILE = 256
FORMAT = "webp"
_LUT = np.array(COLORS, dtype=np.float32)


def render_tile(top_y, top_b):
    """Encoded image of one generated tile: block colours, shaded by the slope. Arrays are [x, z]."""
    y = top_y.astype(np.float32)
    shade = np.clip(1.0 - 0.5 * (np.gradient(y, axis=0) + np.gradient(y, axis=1)), 0.45, 1.4)[..., None]
    img = np.clip(_LUT[top_b] * shade, 0, 255).astype(np.uint8).transpose(1, 0, 2)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, FORMAT, quality=82, method=4)
    return buf.getvalue()


def tile_name(tx, tz):
    return f"{tx}_{tz}.{FORMAT}"


def zmax(region):
    n = max(region.X1 - region.X0, region.Z1 - region.Z0) / TILE
    return max(0, math.ceil(math.log2(max(n, 1))))


def _path(root, z, i, j):
    return root / "tiles" / str(z) / str(i) / f"{j}.{FORMAT}"


def build(world_dir, web_dir, region, tiles, places, spawn=None, name=""):
    """Copy the generated tiles' images (web_dir) into the world's map, rebuild the zoomed-out
    tiles above them and write the map's description. `tiles`: the generated tiles (all of
    them, or the part regenerated - the rest of the map stays)."""
    root = Path(world_dir) / MAP_DIR
    meta_path = root / "meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    zm = zmax(region)
    if old and (old.get("x0"), old.get("z0"), old.get("zmax")) != (region.X0, region.Z0, zm):
        shutil.rmtree(root, ignore_errors=True)  # another region: start over
    dirty = set()
    for tx, tz in tiles:
        src = Path(web_dir) / tile_name(tx, tz)
        if not src.exists():
            continue
        i, j = (tx - region.X0) // TILE, (tz - region.Z0) // TILE
        dst = _path(root, zm, i, j)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dirty.add((i, j))
    for z in range(zm - 1, -1, -1):
        dirty = {(i // 2, j // 2) for i, j in dirty}
        for i, j in dirty:
            out = Image.new("RGBA", (2 * TILE, 2 * TILE), (0, 0, 0, 0))
            for di in (0, 1):
                for dj in (0, 1):
                    p = _path(root, z + 1, 2 * i + di, 2 * j + dj)
                    if p.exists():
                        out.paste(Image.open(p).convert("RGBA"), (di * TILE, dj * TILE))
            dst = _path(root, z, i, j)
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.resize((TILE, TILE), Image.LANCZOS).save(dst, FORMAT, quality=82, method=4)
    meta = {"name": name, "x0": region.X0, "z0": region.Z0, "x1": region.X1, "z1": region.Z1, "zmax": zm,
            "tile": TILE, "format": FORMAT, "spawn": list(spawn) if spawn else None,
            "places": [[round(x, 1), round(z, 1), n, k, r] for x, z, n, k, r in places], "updated": time.time()}
    root.mkdir(parents=True, exist_ok=True)
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp.replace(meta_path)
    return meta


def load(world_dir):
    p = Path(world_dir) / MAP_DIR / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tile_path(world_dir, z, i, j):
    return _path(Path(world_dir) / MAP_DIR, z, i, j)


def area_name(places, x, z, near_m=1500.0, scale=1.0):
    """'大きな地名 小さな地名' around block (x, z): the nearest town-level place and the nearest
    smaller one within `near_m`. Places: [x, z, name, kind, rank]."""
    if not places:
        return ""
    big = [p for p in places if p[4] >= 3]
    small = [p for p in places if p[4] < 3]

    def nearest(ps, limit=None):
        if not ps:
            return None
        d = [math.hypot(p[0] - x, p[1] - z) * scale for p in ps]
        k = int(np.argmin(d))
        return ps[k] if limit is None or d[k] <= limit else None

    a, b = nearest(big), nearest(small, near_m)
    return " ".join(p[2] for p in (a, b) if p)
