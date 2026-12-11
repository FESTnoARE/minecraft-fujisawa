"""Public map page: the active world's map, its place names and where the players are.

Served on its own port (cfg.map_port), apart from the dashboard: only this app may be opened to
the internet (port forwarding / tunnel). Everything except the page itself needs the shared map
passphrase that the game shows to the players (behaviour pack, bds/mappack.py). Changing the
passphrase ends every map session.
"""

import hashlib
import secrets
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse

from .. import mapview

STATIC = Path(__file__).resolve().parent / "static"
PAGES = {"": "map.html", "map.js": "map.js", "map.css": "map.css",
         "leaflet.js": "vendor/leaflet/leaflet.js", "leaflet.css": "vendor/leaflet/leaflet.css"}
FRESH_S = 15  # player positions older than this are not shown (left the game, server stopped)
FAIL_WINDOW_S, FAIL_PER_CLIENT, FAIL_TOTAL = 600, 10, 60  # wrong passphrases allowed per 10 minutes


def session_value(cfg):
    """Cookie value of a map session: tied to the current passphrase (a new one ends all sessions)."""
    return hashlib.sha256(f"regionmap-map:{cfg.token_hash}:{cfg.map_passphrase}".encode()).hexdigest()


class _Limiter:
    def __init__(self):
        self.lock = threading.Lock()
        self.fails = deque()  # (time, client)

    def blocked(self, client):
        with self.lock:
            now = time.time()
            while self.fails and now - self.fails[0][0] > FAIL_WINDOW_S:
                self.fails.popleft()
            mine = sum(1 for _, c in self.fails if c == client)
            return mine >= FAIL_PER_CLIENT or len(self.fails) >= FAIL_TOTAL

    def fail(self, client):
        with self.lock:
            self.fails.append((time.time(), client))


def create_public_app(cfg, bds=None, worlds=None):
    app = FastAPI(title="RegionMap map", docs_url=None, redoc_url=None, openapi_url=None)
    limiter = _Limiter()

    def authed(request: Request):
        tok = request.cookies.get("rm_map", "")
        if not (cfg.map_passphrase and secrets.compare_digest(tok, session_value(cfg))):
            raise HTTPException(401, "合言葉を入れてください")

    def world_dir():
        name = bds.active_world() if bds is not None else None
        if not name or worlds is None or not worlds.exists(name):
            raise HTTPException(404, "公開中のワールドがありません")
        return worlds.path(name)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["X-Frame-Options"] = "DENY"
        return resp

    @app.post("/api/login")
    async def login(request: Request, response: Response):
        client = request.client.host if request.client else "?"
        if limiter.blocked(client):
            raise HTTPException(429, "間違いが多すぎます。しばらくしてから入れてください")
        body = await request.json()
        given = str((body or {}).get("passphrase", "")).strip().lower()
        if not cfg.map_passphrase or not secrets.compare_digest(given, cfg.map_passphrase):
            limiter.fail(client)
            raise HTTPException(401, "合言葉が違います")
        response.set_cookie("rm_map", session_value(cfg), httponly=True, samesite="lax", max_age=3600 * 24 * 30)
        return {"ok": True}

    @app.get("/api/map")
    def map_info(request: Request, response: Response):
        authed(request)
        meta = mapview.load(world_dir())
        if meta is None:
            raise HTTPException(404, "このワールドの地図はまだありません(ワールドを作り直すとできます)")
        response.headers["Cache-Control"] = "no-store"
        return meta

    @app.get("/api/players")
    def players(request: Request, response: Response):
        authed(request)
        response.headers["Cache-Control"] = "no-store"
        now = time.time()
        pos = dict(getattr(bds, "positions", {}) or {}) if bds is not None else {}
        return {"players": [{"name": n, **p} for n, p in sorted(pos.items()) if now - p.get("t", 0) < FRESH_S],
                "time": now}

    @app.get("/tiles/{z}/{i}/{j}.webp")
    def tile(z: int, i: int, j: int, request: Request):
        authed(request)
        p = mapview.tile_path(world_dir(), z, i, j)
        if not p.is_file():
            raise HTTPException(404)
        return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "private, max-age=300"})

    @app.get("/{name:path}")  # last: the API routes above win
    def page(name: str):
        rel = PAGES.get(name)
        if rel is None and name.startswith("images/") and "/" not in name[7:] and ".." not in name:
            rel = "vendor/leaflet/" + name if (STATIC / "vendor/leaflet" / name).is_file() else None
        if rel is None:
            raise HTTPException(404)
        return FileResponse(STATIC / rel, headers={"Cache-Control": "no-cache"})

    return app
