"""Map metadata, estimates, geocoding and map overlay endpoints."""

import asyncio
import math as _math

from fastapi import HTTPException, Request, Response

from .. import estimate as est
from .. import params as P
from ..project import DEFAULT_GAME
from .map_services import Geocoder, build_grid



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

        try:
            return await asyncio.to_thread(build_grid, body["region"])
        except Exception as ex:
            raise HTTPException(400, f"範囲が不正です: {ex}")


    geocoder = Geocoder()

    @app.get("/api/geocode", dependencies=[A])
    def geocode(q: str):
        try:
            return geocoder.search(q)
        except RuntimeError as ex:
            raise HTTPException(502, str(ex))

    @app.get("/api/aerial/{z}/{x}/{y}.png", dependencies=[A])
    async def aerial_tile(z: int, x: int, y: int):
        """Land cover classified from aerial photos, as a map overlay (cached like generation)."""
        from ..sources import aerial
        if not (10 <= z <= 17):
            raise HTTPException(404, "ズームの範囲外です")
        n = 2 ** z
        lon = (x + 0.5) / n * 360.0 - 180.0
        lat = _math.degrees(_math.atan(_math.sinh(_math.pi * (1 - 2 * (y + 0.5) / n))))
        src = aerial.source_for((lat, lon, lat, lon))
        z_src = min(z, aerial.SOURCES[src]["max_zoom"])
        if z_src != z:  # beyond the photo's zoom: Leaflet scales the parent tile (maxNativeZoom)
            raise HTTPException(404, "ズームの範囲外です")
        png = await asyncio.to_thread(aerial.overlay_png, src, z, x, y)
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


