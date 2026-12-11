"""Building footprints from GSI vector tiles (国土地理院 最適化ベクトルタイル optimal_bvmap-v1, layer BldA).

Used to fill gaps in OpenStreetMap inside Japan. Footprints overlapping OSM buildings are dropped.
"""

import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from shapely.geometry import Polygon, box

from . import mvt
from .cachefile import atomic_write


def frame(ext):
    return box(0, 0, ext, ext)

URL = "https://cyberjapandata.gsi.go.jp/xyz/optimal_bvmap-v1/{z}/{x}/{y}.pbf"
ZOOM = 16
CACHE = Path(os.environ.get("REGIONMAP_DATA", Path(__file__).resolve().parents[2] / "data")) / "gsi_bv"
UA = {"User-Agent": "RegionMap/0.1 (+local Minecraft map generator)"}
ATTRIBUTION = "建物: 国土地理院 ベクトルタイル(最適化ベクトルタイル)"
# vt_code -> (kind, default levels)
KINDS = {3101: ("yes", None), 3102: ("commercial", 3), 3103: ("apartments", 8), 3111: ("roof", 1),
         3112: ("commercial", 3)}

_lock = threading.Lock()


def _tile_range(bbox, z=ZOOM):
    s, w, n, e = bbox
    nt = 2**z

    def tx(lon):
        return int((lon + 180.0) / 360.0 * nt)

    def ty(lat):
        return int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * nt)

    return range(tx(w), tx(e) + 1), range(ty(n), ty(s) + 1)


def _fetch(x, y, z=ZOOM):
    p = CACHE / str(z) / str(x) / f"{y}.pbf"
    if p.exists():
        return p.read_bytes()
    for attempt in range(5):
        try:
            r = requests.get(URL.format(z=z, x=x, y=y), timeout=30, headers=UA)
            if r.status_code in (200, 404):
                data = r.content if r.status_code == 200 else b""
                atomic_write(p, data)
                return data
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to download GSI vector tile {z}/{x}/{y}")


def _to_lonlat(x, y, tx, ty, extent, z=ZOOM):
    n = 2**z
    lon = (tx + x / extent) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + y / extent) / n))))
    return lon, lat


def footprints(bbox, progress=None, cancel=None):
    """List of {"rings": [[(lon, lat), ...] (outer first, then holes)], "code": vt_code, "id": str}."""
    xs, ys = _tile_range(bbox)
    tiles = [(x, y) for x in xs for y in ys]
    out = []
    done = [0]

    def work(t):
        if cancel is not None and cancel.is_set():
            return []
        data = _fetch(*t)
        res = []
        if data:
            layer = mvt.decode(data, layers={"BldA"}).get("BldA")
            if layer:
                ext = layer["extent"]
                for k, f in enumerate(layer["features"]):
                    if f["type"] != 3:
                        continue
                    tile_polys = []
                    for part in f["parts"]:
                        if len(part) < 4:
                            continue
                        if mvt.ring_area(part) > 0 or not tile_polys:  # exterior (clockwise in tile coords)
                            tile_polys.append([part])
                        else:
                            tile_polys[-1].append(part)
                    for j, rings in enumerate(tile_polys):
                        # clip to this tile exactly: tiles carry a buffer, so a building near an edge
                        # would otherwise appear twice (once per neighbouring tile)
                        try:
                            poly = Polygon(rings[0], rings[1:])
                            if not poly.is_valid:
                                poly = poly.buffer(0)
                            poly = poly.intersection(frame(ext))
                        except Exception:
                            continue
                        for g in getattr(poly, "geoms", [poly]):
                            if g.geom_type != "Polygon" or g.area < 1:
                                continue
                            edge = g.boundary.intersection(frame(ext).boundary).length > 0
                            conv = [[_to_lonlat(px, py, t[0], t[1], ext) for px, py in r.coords]
                                    for r in [g.exterior, *g.interiors]]
                            res.append({"rings": conv, "code": f["props"].get("vt_code"), "edge": edge,
                                        "id": f"gsi:{t[0]}:{t[1]}:{k}:{j}"})
        with _lock:
            done[0] += 1
            if progress and done[0] % 50 == 0:
                progress(done[0], len(tiles))
        return res

    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(work, tiles):
            out.extend(r)
    if cancel is not None and cancel.is_set():
        raise InterruptedError("cancelled")
    return out
