"""Map metadata, estimates, geocoding and map overlay endpoints."""

import asyncio
import re
import threading
import time

import requests
from fastapi import HTTPException, Request, Response

from .. import estimate as est
from .. import params as P
from ..project import DEFAULT_GAME
from ..region import Region

UA = {"User-Agent": "RegionMap/0.1 (+local Minecraft map generator)"}


def register(app, A, cfg):
    # ------------------------------------------------------------ meta / estimate
    @app.get("/api/meta", dependencies=[A])
    def meta():
        return {"defaults": P.DEFAULTS, "presets": P.PRESETS, "climates": P.CLIMATES,
                "game_defaults": DEFAULT_GAME}

    @app.post("/api/estimate", dependencies=[A])
    async def estimate(request: Request):
        body = await request.json()
        params = P.resolve(body.get("params"), body.get("preset"))
        try:
            return await asyncio.to_thread(est.estimate, body["region"], params, cfg.workers, cfg.budget_bytes,
                                           cfg.max_seconds, str(cfg.data))
        except Exception as ex:
            raise HTTPException(400, f"見積もりに失敗しました: {ex}")

    @app.post("/api/grid", dependencies=[A])
    async def grid(request: Request):
        """Map overlay: tile rectangles and warped grid lines (lat/lon) for a region spec."""
        body = await request.json()

        def build():
            import numpy as np
            from ..region import TILE
            rd = dict(body["region"])
            rd.setdefault("projection", "tmerc")
            rd["scale"] = float(rd.get("scale") or 1.0)
            region = Region.from_dict(rd)
            out = {"bounds": [region.X0, region.Z0, region.X1, region.Z1], "tiles": [], "lines": []}
            if region.mode == "landmarks":  # nothing to overlay on the real map: send the layout instead
                out["layout"] = region.layout_dict()
                return out
            if region.tile_count() <= 6000:
                for tx, tz in region.tiles():
                    (s, w), (n, e) = _bounds(region, (tx, tz, tx + TILE, tz + TILE))
                    out["tiles"].append([tx, tz, s, w, n, e])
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

        from ..pipeline import area_bounds as _bounds
        try:
            return await asyncio.to_thread(build)
        except Exception as ex:
            raise HTTPException(400, f"範囲が不正です: {ex}")

    _geo = {"t": 0.0, "cache": {}}
    _geo_lock = threading.Lock()

    @app.get("/api/geocode", dependencies=[A])
    def geocode(q: str):
        q = q.strip()[:200]
        if not q:
            return []
        with _geo_lock:
            if q in _geo["cache"]:
                return _geo["cache"][q]
            wait = 1.1 - (time.time() - _geo["t"])  # Nominatim policy: max 1 request/second
            if wait > 0:
                time.sleep(wait)
            _geo["t"] = time.time()
            r = requests.get("https://nominatim.openstreetmap.org/search",
                             params={"q": q, "format": "jsonv2", "limit": 6}, headers=UA, timeout=20)
            if r.status_code != 200:
                raise HTTPException(502, "地名検索に失敗しました")
            out = [{"name": d.get("display_name"), "lat": float(d["lat"]), "lon": float(d["lon"]),
                    "bbox": [float(v) for v in d.get("boundingbox", [])]} for d in r.json()]
            _geo["cache"][q] = out
            return out

    @app.get("/api/aerial/{z}/{x}/{y}.png", dependencies=[A])
    async def aerial_tile(z: int, x: int, y: int):
        """Land cover classified from aerial photos, as a map overlay (cached like generation)."""
        import math as _m

        from ..sources import aerial
        if not (10 <= z <= 17):
            raise HTTPException(404, "ズームの範囲外です")
        n = 2 ** z
        lon = (x + 0.5) / n * 360.0 - 180.0
        lat = _m.degrees(_m.atan(_m.sinh(_m.pi * (1 - 2 * (y + 0.5) / n))))
        src = aerial.source_for((lat, lon, lat, lon))
        z_src = min(z, aerial.SOURCES[src]["max_zoom"])
        if z_src != z:  # beyond the photo's zoom: Leaflet scales the parent tile (maxNativeZoom)
            raise HTTPException(404, "ズームの範囲外です")
        png = await asyncio.to_thread(aerial.overlay_png, src, z, x, y)
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


