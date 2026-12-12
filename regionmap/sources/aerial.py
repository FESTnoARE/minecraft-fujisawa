"""Land cover from aerial / satellite photos (where OpenStreetMap has no land use).

  gsi : 国土地理院 シームレス空中写真 (Japan, ~1-2 m at the zooms used here)
  eox : Sentinel-2 cloudless 2016 by EOX (worldwide, 10 m; CC BY 4.0)
  auto: gsi inside Japan, eox elsewhere

Each photo tile is classified once and only the class raster is cached (data/aerial/...):

  0 unknown, 1 forest, 2 grass (meadows, lawns, green fields), 3 field / bare soil,
  4 built-up (roofs, roads, car parks), 5 water

The classifier uses colour (excess green, brightness, saturation, blueness) and texture (local
spread of brightness: tree crowns and buildings are rough, lawns, fields and water smooth),
then a majority filter. It is deliberately simple; OSM land use always wins over it.
"""

import io
import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scipy import ndimage as ndi

from .cachefile import atomic_write
from .http import RequestCancelled, get_response_bytes

CACHE = Path(os.environ.get("REGIONMAP_DATA", Path(__file__).resolve().parents[2] / "data")) / "aerial"
UA = {"User-Agent": "RegionMap/0.1 (+local Minecraft map generator)"}
CLASSES = ("unknown", "forest", "grass", "field", "built", "water")
UNKNOWN, FOREST, GRASS, FIELD, BUILT, WATER = range(6)
COLORS = [(0, 0, 0, 0), (34, 102, 51, 170), (140, 200, 90, 170), (210, 180, 100, 170), (150, 150, 155, 170),
          (60, 110, 220, 170)]  # RGBA for the map overlay

SOURCES = {
    "gsi": {"url": "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", "max_zoom": 17,
            "photo_zoom": 18,  # finest photos (~0.5 m): paved surfaces (sources/pavement.py)
            "attribution": "航空写真: 国土地理院 シームレス空中写真"},
    "eox": {"url": "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg", "max_zoom": 15,
            "attribution": "Sentinel-2 cloudless 2016 by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2016), CC BY 4.0"},
}
CLASS_VERSION = 1

_lock = threading.Lock()
_mem = OrderedDict()  # (src, z, x, y) -> class array
_MEM_MAX = 256


def source_for(bbox):
    from .dem import in_japan
    return "gsi" if in_japan(bbox) else "eox"


def zoom_for(src, lat, m_per_block):
    """Photo zoom with pixels about as large as a block (never finer than ~1 m)."""
    m_per_px0 = 156543.03 * math.cos(math.radians(lat))
    z = int(round(math.log2(m_per_px0 / max(m_per_block, 1.0))))
    return max(10, min(SOURCES[src]["max_zoom"], z))


def classify(rgb):
    """(H, W, 3) uint8 photo -> (H, W) uint8 classes."""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = (r + g + b) / 3.0
    exg = 2 * g - r - b
    sat = a.max(axis=2) - a.min(axis=2)
    tex = np.sqrt(np.maximum(ndi.uniform_filter(lum * lum, 5) - ndi.uniform_filter(lum, 5) ** 2, 0.0))
    exg_s = ndi.uniform_filter(exg, 3)
    out = np.full(lum.shape, UNKNOWN, dtype=np.uint8)
    green = exg_s > 12
    out[green & ((tex > 11) | (lum < 75))] = FOREST
    out[green & (tex <= 11) & (lum >= 75)] = GRASS
    warm = ndi.uniform_filter(r - b, 5)  # dry grass, fields and bare soil are warm; roofs and roads not
    soil = ~green & (warm > 14) & (lum > 80) & (tex < 26)
    out[soil] = FIELD
    grey = ~green & ~soil & (sat < 40) & (lum > 60)
    out[grey] = BUILT
    water = (b > r + 6) & (b >= g - 4) & (lum < 120) & (tex < 9) & ~green
    water |= (lum < 55) & (tex < 6) & (exg_s < 8)  # dark, smooth: deep or shaded water
    out[water] = WATER
    out[(lum < 35) & ~water] = UNKNOWN  # deep shadow: no idea
    # majority filter (5 x 5) to remove speckle
    counts = np.stack([ndi.uniform_filter((out == c).astype(np.float32), 5) for c in range(len(CLASSES))])
    return counts.argmax(axis=0).astype(np.uint8)


def download(src, z, x, y, cancel=None):
    """(HTTP status or None, body) of one photo tile, retried on network errors."""
    url = SOURCES[src]["url"].format(z=z, x=x, y=y)
    status = None
    content = b""
    for attempt in range(4):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        try:
            status, content = get_response_bytes(
                requests.get, url, headers=UA, cancel=cancel,
                timeout=(10, 15), max_bytes=8 * 1024 * 1024,
            )
            if status in (200, 404, 204):
                break
        except RequestCancelled:
            raise
        except requests.RequestException:
            pass
        if cancel is not None and cancel.wait(2 * (attempt + 1)):
            raise InterruptedError("cancelled")
        if cancel is None:
            time.sleep(2 * (attempt + 1))
    time.sleep(0.05)  # be gentle with the tile servers
    return status, content


def class_tile(src, z, x, y, fetch=True, cancel=None):
    """Classified tile (256 x 256 uint8) or None when the photo does not exist / is not cached."""
    key = (src, z, x, y)
    with _lock:
        if key in _mem:
            _mem.move_to_end(key)
            return _mem[key]
    path = CACHE / f"{src}-v{CLASS_VERSION}" / str(z) / str(x) / f"{y}.png"
    arr = None
    if path.exists():
        data = path.read_bytes()
        arr = np.asarray(Image.open(io.BytesIO(data))) if data else None
    elif fetch:
        status, content = download(src, z, x, y, cancel=cancel)
        if status == 200 and content:
            try:
                rgb = np.asarray(Image.open(io.BytesIO(content)).convert("RGB"))
                arr = classify(rgb)
            except OSError:
                arr = None
        if arr is not None:
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG", optimize=True)
            atomic_write(path, buf.getvalue())
        elif status in (404, 204):
            atomic_write(path, b"")  # empty file = no photo here
    with _lock:
        _mem[key] = arr
        if len(_mem) > _MEM_MAX:
            _mem.popitem(last=False)
    return arr


def _pixel(lat, lon, z):
    n = 2 ** z
    px = (np.asarray(lon) + 180.0) / 360.0 * n * 256.0
    py = (1.0 - np.arcsinh(np.tan(np.radians(np.asarray(lat)))) / math.pi) / 2.0 * n * 256.0
    return px, py


def tiles_for(bbox, z):
    s, w, n, e = bbox
    px0, py1 = _pixel(s, w, z)
    px1, py0 = _pixel(n, e, z)
    return [(x, y) for x in range(int(px0 // 256), int(px1 // 256) + 1) for y in range(int(py0 // 256), int(py1 // 256) + 1)]


def plan(bboxes, m_per_block, source="auto", max_tiles=1500):
    """(source, zoom) for a set of boxes: about a block per pixel, fewer tiles than max_tiles."""
    s = min(b[0] for b in bboxes)
    n = max(b[2] for b in bboxes)
    w = min(b[1] for b in bboxes)
    e = max(b[3] for b in bboxes)
    src = source_for((s, w, n, e)) if source == "auto" else source
    z = zoom_for(src, (s + n) / 2, m_per_block)
    while z > 10 and sum(len(tiles_for(b, z)) for b in bboxes) > max_tiles:
        z -= 1
    return src, z


def prefetch(src, z, bboxes, progress=None, cancel=None):
    """Download and classify every tile the boxes need (so generation workers only read the cache)."""
    todo = []
    for bb in bboxes:
        todo += [t for t in tiles_for(bb, z) if t not in todo]
    for k, (x, y) in enumerate(todo):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        class_tile(src, z, x, y, cancel=cancel)
        if progress and (k % 20 == 0 or k == len(todo) - 1):
            progress(k + 1, len(todo))
    return len(todo)


def sample(src, z, lat, lon, fetch=False):
    """Class at each lat/lon (nearest pixel)."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    px, py = _pixel(lat, lon, z)
    tx, ty = np.floor(px / 256).astype(np.int64), np.floor(py / 256).astype(np.int64)
    out = np.zeros(lat.shape, dtype=np.uint8)
    for key in set(zip(tx.ravel().tolist(), ty.ravel().tolist())):
        t = class_tile(src, z, key[0], key[1], fetch=fetch)
        if t is None:
            continue
        sel = (tx == key[0]) & (ty == key[1])
        ix = np.clip((px[sel] - key[0] * 256).astype(np.int64), 0, 255)
        iy = np.clip((py[sel] - key[1] * 256).astype(np.int64), 0, 255)
        out[sel] = t[iy, ix]
    return out


def overlay_png(src, z, x, y):
    """RGBA PNG of the classes for the dashboard map."""
    t = class_tile(src, z, x, y)
    if t is None:
        t = np.zeros((256, 256), dtype=np.uint8)
    lut = np.array(COLORS, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(lut[t], mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()
