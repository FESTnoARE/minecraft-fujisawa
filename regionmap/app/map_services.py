"""Application services for map overlays and geocoding."""

import re
import threading
import time

import requests

UA = {"User-Agent": "RegionMap/0.1 (+local Minecraft map generator)"}


def build_grid(region_data):
    """Build tile rectangles and warped latitude/longitude grid lines."""
    import numpy as np

    from ..pipeline import area_bounds
    from ..region import TILE, Region

    rd = dict(region_data)
    rd.setdefault("projection", "tmerc")
    rd["scale"] = float(rd.get("scale") or 1.0)
    region = Region.from_dict(rd)
    out = {"bounds": [region.X0, region.Z0, region.X1, region.Z1], "tiles": [], "lines": []}
    if region.mode == "landmarks":
        out["layout"] = region.layout_dict()
        return out
    if region.tile_count() <= 6000:
        for tx, tz in region.tiles():
            (south, west), (north, east) = area_bounds(region, (tx, tz, tx + TILE, tz + TILE))
            out["tiles"].append([tx, tz, south, west, north, east])
    span = max(region.X1 - region.X0, region.Z1 - region.Z0)
    step = TILE * max(1, int(span / TILE / 24))
    zs = np.linspace(region.Z0, region.Z1, 48)
    xs = np.linspace(region.X0, region.X1, 48)
    for x in range(region.X0, region.X1 + 1, step):
        lat, lon = region.to_latlon(np.full_like(zs, x), zs)
        out["lines"].append(np.column_stack([lat, lon]).round(6).tolist())
    for z in range(region.Z0, region.Z1 + 1, step):
        lat, lon = region.to_latlon(xs, np.full_like(xs, z))
        out["lines"].append(np.column_stack([lat, lon]).round(6).tolist())
    out["step"] = step
    return out


class Geocoder:
    """Rate-limited, in-memory cached Nominatim search client."""

    def __init__(self, min_interval=1.1, request_get=None, clock=None, sleeper=None):
        self.min_interval = min_interval
        self._request_get = request_get or requests.get
        self._clock = clock or time.time
        self._sleep = sleeper or time.sleep
        self._last_request = 0.0
        self._cache = {}
        self._lock = threading.Lock()

    def search(self, query):
        query = (query or "").strip()[:200]
        if not query:
            return []
        with self._lock:
            if query in self._cache:
                return self._cache[query]
            wait = self.min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = self._clock()
            response = self._request_get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "jsonv2", "limit": 6},
                headers=UA,
                timeout=20,
            )
            if response.status_code != 200:
                raise RuntimeError("地名検索に失敗しました")
            results = [
                {
                    "name": item.get("display_name"),
                    "lat": float(item["lat"]),
                    "lon": float(item["lon"]),
                    "bbox": [float(value) for value in item.get("boundingbox", [])],
                }
                for item in response.json()
            ]
            self._cache[query] = results
            return results
