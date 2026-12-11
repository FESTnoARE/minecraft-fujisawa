"""The finest aerial photos along paved roads, for the real shape of the paved surface.

Only sources with sub-metre photos have a photo zoom (aerial.SOURCES[src]["photo_zoom"]; today
the GSI seamless photos of Japan, ~0.5 m at zoom 18). The photos are cached as downloaded
(data/photo/<src>/<z>/<x>/<y>.jpg, empty file = no photo) and only for the tiles around paved
roads; roadwidth.py measures one width per road route on them.
"""

import io
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from PIL import Image

from . import aerial
from .cachefile import atomic_write

CACHE = aerial.CACHE.parent / "photo"
PAVED = ("asphalt", "paving")
MIN_ZOOM = 16  # coarser photos (> ~2 m) do not show the edges of a road

_lock = threading.Lock()
_mem = OrderedDict()  # (src, z, x, y) -> (256, 256, 3) uint8 or None
_MEM_MAX = 192


def source(bboxes, choice="auto"):
    """Photo source with sub-metre photos for these boxes, or None."""
    s, w = min(b[0] for b in bboxes), min(b[1] for b in bboxes)
    n, e = max(b[2] for b in bboxes), max(b[3] for b in bboxes)
    src = aerial.source_for((s, w, n, e)) if choice == "auto" else choice
    return src if aerial.SOURCES.get(src, {}).get("photo_zoom") else None


def road_tiles(roads, region, z, corridor_m):
    """Photo tiles around the paved roads (block coordinates) of a region."""
    ls = float(region.scale)
    step = max(1.0, 20.0 / ls)
    xs, zs = [], []
    for r in roads:
        if r.tunnel or r.surface not in PAVED:
            continue
        line = r.line
        n = max(2, int(line.length / step) + 1)
        pts = shapely.get_coordinates(shapely.line_interpolate_point(line, np.linspace(0, line.length, n)))
        pad = r.width / 2 + corridor_m / ls + 2
        for dx, dz in ((0, 0), (-pad, -pad), (pad, -pad), (-pad, pad), (pad, pad)):
            xs.append(pts[:, 0] + dx)
            zs.append(pts[:, 1] + dz)
    if not xs:
        return []
    xs, zs = np.concatenate(xs), np.concatenate(zs)
    m = 40  # generation tiles look a little past their edge (generate.M)
    keep = (xs >= region.X0 - m) & (xs < region.X1 + m) & (zs >= region.Z0 - m) & (zs < region.Z1 + m)
    if region.mode == "landmarks":  # photos only of the real places, not of the land between them
        keep &= region.inside(xs, zs)
    xs, zs = xs[keep], zs[keep]
    if not len(xs):
        return []
    lat, lon = region.to_latlon(xs, zs)
    px, py = aerial._pixel(lat, lon, z)
    keys = np.unique(np.stack([np.floor(px / 256), np.floor(py / 256)], axis=1).astype(np.int64), axis=0)
    return [tuple(k) for k in keys.tolist()]


def plan(roads, region, src, corridor_m, max_tiles):
    """(zoom, tiles): the finest zoom whose tiles fit in max_tiles, or (None, []) if none does."""
    for z in range(aerial.SOURCES[src]["photo_zoom"], MIN_ZOOM - 1, -1):
        tiles = road_tiles(roads, region, z, corridor_m)
        if len(tiles) <= max_tiles:
            return z, tiles
    return None, []


def _path(src, z, x, y):
    return CACHE / src / str(z) / str(x) / f"{y}.jpg"


def photo_tile(src, z, x, y, fetch=False):
    """(256, 256, 3) uint8 photo, or None where there is none (or it is not cached)."""
    key = (src, z, x, y)
    with _lock:
        if key in _mem:
            _mem.move_to_end(key)
            return _mem[key]
    path = _path(src, z, x, y)
    data = None
    if path.exists():
        data = path.read_bytes()
    elif fetch:
        status, content = aerial.download(src, z, x, y)
        if status == 200 and content:
            data = content
            atomic_write(path, data)
        elif status in (404, 204):
            atomic_write(path, b"")  # empty file = no photo here
    arr = None
    if data:
        try:
            arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        except OSError:
            arr = None
    with _lock:
        _mem[key] = arr
        if len(_mem) > _MEM_MAX:
            _mem.popitem(last=False)
    return arr


def prefetch(src, z, tiles, progress=None, cancel=None, workers=4):
    """Download the tiles not cached yet (so generation workers only read the cache)."""
    todo = [t for t in tiles if not _path(src, z, *t).exists()]

    def one(t):
        if cancel is not None and cancel.is_set():
            return
        if not _path(src, z, *t).exists():
            photo_tile(src, z, t[0], t[1], fetch=True)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(one, todo):
            done += 1
            if progress and (done % 50 == 0 or done == len(todo)):
                progress(done, len(todo))
    if cancel is not None and cancel.is_set():
        raise InterruptedError("cancelled")
    return len(todo)


def sample_rgb(src, z, lat, lon):
    """(rgb float32 [..., 3], have bool [...]) at each lat/lon (nearest pixel)."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    px, py = aerial._pixel(lat, lon, z)
    tx, ty = np.floor(px / 256).astype(np.int64), np.floor(py / 256).astype(np.int64)
    rgb = np.zeros(lat.shape + (3,), dtype=np.float32)
    have = np.zeros(lat.shape, dtype=bool)
    for key in set(zip(tx.ravel().tolist(), ty.ravel().tolist())):
        t = photo_tile(src, z, key[0], key[1])
        if t is None:
            continue
        sel = (tx == key[0]) & (ty == key[1])
        ix = np.clip((px[sel] - key[0] * 256).astype(np.int64), 0, 255)
        iy = np.clip((py[sel] - key[1] * 256).astype(np.int64), 0, 255)
        rgb[sel] = t[iy, ix]
        have[sel] = True
    return rgb, have
