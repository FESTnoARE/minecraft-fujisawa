"""Elevation sources (XYZ PNG tiles) with on-disk cache and bilinear sampling.

  gsi       : 国土地理院 標高タイル. dem5a_png (zoom 15, ~5 m laser) with dem_png (zoom 14, ~10 m) fallback.
  terrarium : AWS Terrain Tiles (Mapzen terrarium encoding), worldwide, ~30 m source data.
  auto      : gsi inside Japan, terrarium elsewhere.
"""

import io
import math
import os
from collections import OrderedDict
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import requests

from .cachefile import atomic_write
from .http import RequestCancelled, get_response_bytes
from PIL import Image

CACHE = Path(os.environ.get("REGIONMAP_DATA", Path(__file__).resolve().parents[2] / "data")) / "dem"
UA = {"User-Agent": "RegionMap/0.1 (+local Minecraft map generator)"}

# Decoded tiles are process-wide, but bounded by both count and resident bytes.
DEM_CACHE_MAX_BYTES = max(0, int(os.environ.get("REGIONMAP_DEM_CACHE_MB", "128"))) * 1024 * 1024
DEM_CACHE_MAX_TILES = max(1, int(os.environ.get("REGIONMAP_DEM_CACHE_TILES", "512")))
_tiles = OrderedDict()
_cache_bytes = 0
_lock = threading.Lock()


def _cache_get(key):
    with _lock:
        if key not in _tiles:
            return None, False
        value = _tiles.pop(key)
        _tiles[key] = value
        return value, True


def _cache_put(key, value):
    global _cache_bytes
    size = int(value.nbytes) if isinstance(value, np.ndarray) else 0
    with _lock:
        if key in _tiles:
            old = _tiles.pop(key)
            _cache_bytes -= int(old.nbytes) if isinstance(old, np.ndarray) else 0
        if size > DEM_CACHE_MAX_BYTES or DEM_CACHE_MAX_BYTES <= 0:
            return
        _tiles[key] = value
        _cache_bytes += size
        while _tiles and (
            len(_tiles) > DEM_CACHE_MAX_TILES or _cache_bytes > DEM_CACHE_MAX_BYTES
        ):
            _, old = _tiles.popitem(last=False)
            _cache_bytes -= int(old.nbytes) if isinstance(old, np.ndarray) else 0


def _decode_gsi(png):
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(np.int64)
    v = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
    h = (np.where(v < 2**23, v, v - 2**24) * 0.01).astype(np.float32)
    h[v == 2**23] = np.nan
    return h


def _decode_terrarium(png):
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(np.float64)
    h = (rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0).astype(np.float32)
    h[h < -0.5] = np.nan  # sea floor: handled as sea / base level
    return h


class TileSet:
    def __init__(self, name, url, zoom, decode):
        self.name, self.url, self.zoom, self.decode = name, url, zoom, decode

    def tile(self, x, y, cancel=None):
        key = (self.name, self.zoom, x, y)
        cached, found = _cache_get(key)
        if found:
            return cached
        path = CACHE / self.name / str(self.zoom) / str(x) / f"{y}.png"
        if path.exists():
            data = path.read_bytes()
        else:
            url = self.url.format(z=self.zoom, x=x, y=y)
            data = b""
            status = None
            for attempt in range(5):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("cancelled")
                try:
                    status, data = get_response_bytes(
                        requests.get, url, headers=UA, cancel=cancel,
                        timeout=(10, 15), max_bytes=2 * 1024 * 1024,
                    )
                    if status in (200, 404):
                        break
                except RequestCancelled:
                    raise
                except requests.RequestException:
                    pass
                if cancel is not None and cancel.wait(2 * (attempt + 1)):
                    raise InterruptedError("cancelled")
                if cancel is None:
                    time.sleep(2 * (attempt + 1))
            if status not in (200, 404):
                raise RuntimeError(f"failed to download {self.name} {self.zoom}/{x}/{y}")
            atomic_write(path, data)  # empty file = tile does not exist
            time.sleep(0.03)
        t = self.decode(data) if data else None
        _cache_put(key, t)
        return t

    def sample(self, lat, lon, cancel=None):
        z = self.zoom
        n = 2**z
        px = (lon + 180.0) / 360.0 * n * 256.0 - 0.5
        py = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2.0 * n * 256.0 - 0.5
        x0, y0 = int(math.floor(px.min())), int(math.floor(py.min()))
        x1, y1 = int(math.floor(px.max())) + 2, int(math.floor(py.max())) + 2
        mosaic = np.full((y1 - y0, x1 - x0), np.nan, dtype=np.float32)
        for tx in range(x0 // 256, (x1 - 1) // 256 + 1):
            for ty in range(y0 // 256, (y1 - 1) // 256 + 1):
                t = self.tile(tx, ty, cancel=cancel)
                if t is None:
                    continue
                gx, gy = tx * 256, ty * 256
                sx0, sy0, sx1, sy1 = max(gx, x0), max(gy, y0), min(gx + 256, x1), min(gy + 256, y1)
                mosaic[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = t[sy0 - gy:sy1 - gy, sx0 - gx:sx1 - gx]
        fx, fy = px - x0, py - y0
        ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
        ax, ay = fx - ix, fy - iy
        m = mosaic
        a, b = m[iy, ix], m[iy, ix + 1]
        c, d = m[iy + 1, ix], m[iy + 1, ix + 1]
        out = a * (1 - ax) * (1 - ay) + b * ax * (1 - ay) + c * (1 - ax) * ay + d * ax * ay
        bad = np.isnan(out)
        if bad.any():  # tolerate a missing neighbour (fall back to the mean of the valid ones)
            stack = np.stack([a, b, c, d])
            out[bad] = np.nanmean(stack[:, bad], axis=0) if np.isfinite(stack[:, bad]).any() else np.nan
        return out


GSI_5A = TileSet("dem5a_png", "https://cyberjapandata.gsi.go.jp/xyz/dem5a_png/{z}/{x}/{y}.png", 15, _decode_gsi)
GSI_10 = TileSet("dem_png", "https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png", 14, _decode_gsi)
TERRARIUM = TileSet("terrarium", "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
                    14, _decode_terrarium)

ATTRIBUTION = {
    "gsi": "標高: 国土地理院 標高タイル",
    "terrarium": "Elevation: AWS Terrain Tiles (Mapzen; SRTM, GMTED, ETOPO1 and others)",
}


class DEM:
    """Chain of tile sets; later sets fill NaNs of earlier ones."""

    def __init__(self, name, chain):
        self.name, self.chain = name, chain

    def sample(self, lat, lon):
        lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        out = np.full(lat.shape, np.nan, dtype=np.float64)
        for ts in self.chain:
            need = np.isnan(out)
            if not need.any():
                break
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                vals = ts.sample(lat, lon, cancel=getattr(self, "cancel", None))
            out[need] = vals[need]
        return out

    @property
    def resolution_m(self):
        return {"gsi": 5.0, "terrarium": 30.0}.get(self.name, 30.0)


JAPAN = (20.0, 122.0, 46.0, 154.0)


def in_japan(bbox):
    s, w, n, e = bbox
    return s >= JAPAN[0] and w >= JAPAN[1] and n <= JAPAN[2] and e <= JAPAN[3]


def make(name, bbox=None):
    if name == "auto":
        name = "gsi" if bbox is not None and in_japan(bbox) else "terrarium"
    if name == "gsi":
        return DEM("gsi", [GSI_5A, GSI_10, TERRARIUM])
    if name == "terrarium":
        return DEM("terrarium", [TERRARIUM])
    raise ValueError(f"unknown DEM source {name}")


def elevation_stats(dem, bbox, n=160):
    """Min / max / percentiles of elevation over a bbox on an n x n grid (NaN ignored)."""
    s, w, nn, e = bbox
    lat, lon = np.meshgrid(np.linspace(s, nn, n), np.linspace(w, e, n), indexing="ij")
    v = dem.sample(lat, lon)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"min": 0.0, "max": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "valid": 0.0}
    rng = float(v.max() - v.min())
    # the grid can miss the true extremes: pad them a little
    return {"min": float(v.min()) - 0.01 * rng, "max": float(v.max()) + 0.03 * rng,
            "p50": float(np.percentile(v, 50)),
            "p90": float(np.percentile(v, 90)), "p99": float(np.percentile(v, 99)),
            "valid": float(v.size) / (n * n)}


def coarse(name, bbox, max_tiles=12):
    """A low-zoom DEM of the same source for quick statistics (few tiles)."""
    if name == "auto":
        name = "gsi" if in_japan(bbox) else "terrarium"
    s, w, n, e = bbox
    base = GSI_10 if name == "gsi" else TERRARIUM
    z = base.zoom
    while z > 3:
        nx = (e - w) / 360.0 * 2**z + 1
        lat_rad = np.radians([s, n])
        y = (1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) / 2.0 * 2**z
        ny = abs(y[0] - y[1]) + 1
        if nx * ny <= max_tiles:
            break
        z -= 1
    return DEM(name, [TileSet(base.name, base.url, z, base.decode)])
