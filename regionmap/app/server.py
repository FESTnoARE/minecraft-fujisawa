"""FastAPI application: REST + SSE for the dashboard."""

import asyncio
import json
import re
import threading
import time
from pathlib import Path

import requests
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import estimate as est
from .. import params as P
from ..project import DEFAULT_GAME, Project
from ..region import Region, VerticalMap
from .config import AppConfig
from .jobs import JobManager

STATIC = Path(__file__).resolve().parent / "static"
NAME_RE = re.compile(r"^[A-Za-z0-9぀-ヿ一-鿿_\- ]{1,48}$")
UA = {"User-Agent": "RegionMap/0.1 (+local Minecraft map generator)"}


def safe_name(name):
    name = (name or "").strip()
    if not NAME_RE.match(name) or name in (".", ".."):
        raise HTTPException(400, "名前に使えるのは英数字・かな・漢字・空白・_-(48文字まで)です")
    return name


def create_app(cfg: AppConfig = None, bds=None, worlds=None):
    cfg = cfg or AppConfig.load()
    if not cfg.token_hash:
        cfg.new_token()
    app = FastAPI(title="RegionMap", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.cfg = cfg
    hooks = {}
    if worlds is not None:
        hooks.update(worlds.job_hooks())
    jobs = JobManager(cfg, hooks)
    app.state.jobs, app.state.bds, app.state.worlds = jobs, bds, worlds
    app.state.shutdown = None  # set by __main__: stops the app (and BDS, saving the world)
    projects_dir = cfg.data / "projects"
    projects_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ auth
    def authed(request: Request):
        tok = request.cookies.get("rm_token")
        h = request.headers.get("authorization", "")
        if h.lower().startswith("bearer "):
            tok = h[7:].strip()
        if not cfg.check_token(tok):
            raise HTTPException(401, "認証が必要です")
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and re.sub(r"^https?://", "", origin) != request.headers.get("host"):
                raise HTTPException(403, "送信元が一致しません")
        return True

    A = Depends(authed)

    @app.get("/api/health")
    def health():
        return {"ok": True, "app": "regionmap", "time": time.time()}

    @app.post("/api/shutdown", dependencies=[A])
    def shutdown(force: bool = False):
        if app.state.shutdown is None:
            raise HTTPException(503, "このプロセスはここからは止められません")
        if jobs.active() and not force:
            raise HTTPException(409, "生成中です。終わってから止めるか、強制して止めてください(生成は後で再開できます)")
        app.state.shutdown()
        return {"ok": True}

    @app.post("/api/login")
    async def login(request: Request, response: Response):
        body = await request.json()
        tok = (body or {}).get("token", "")
        if not cfg.check_token(tok):
            time.sleep(0.5)
            raise HTTPException(401, "トークンが違います")
        response.set_cookie("rm_token", tok, httponly=True, samesite="strict", max_age=3600 * 24 * 180)
        return {"ok": True}

    @app.post("/api/logout")
    def logout(response: Response):
        response.delete_cookie("rm_token")
        return {"ok": True}

    @app.get("/api/session", dependencies=[A])
    def session():
        return {"ok": True, "config": {"tile_url": cfg.tile_url, "workers": cfg.workers, "language": cfg.language,
                                       "budget_bytes": cfg.budget_bytes, "max_seconds": cfg.max_seconds,
                                       "host": cfg.host, "port": cfg.port, "map_on": cfg.map_on,
                                       "map_port": cfg.map_port, "map_url": cfg.map_url,
                                       "map_passphrase": cfg.map_passphrase}}

    @app.put("/api/config", dependencies=[A])
    async def put_config(request: Request):
        body = await request.json()
        allowed = {"tile_url": str, "workers": int, "budget_bytes": float, "max_seconds": float,
                   "backup_keep": int, "backup_interval_h": float, "autostart_server": bool, "host": str,
                   "language": str, "map_on": bool, "map_port": int, "map_url": str}
        url = str(body.get("map_url", cfg.map_url) or "").strip()
        if url and (len(url) > 300 or not re.match(r"^https?://[^\s<>\"']+$", url)):
            raise HTTPException(400, "地図の URL は http:// か https:// で始まる形にしてください")
        port = int(body.get("map_port", cfg.map_port))
        if not (1024 <= port <= 65535) or port == cfg.port:
            raise HTTPException(400, "地図のポートは 1024〜65535 で、画面のポートと違う番号にしてください")
        restart = any(k in body and typ(body[k]) != getattr(cfg, k) for k, typ in
                      (("host", str), ("map_on", bool), ("map_port", int)))
        game_text = "map_url" in body and url != cfg.map_url
        for k, typ in allowed.items():
            if k in body:
                setattr(cfg, k, typ(body[k]) if k != "map_url" else url)
        cfg.workers = max(1, min(16, cfg.workers))
        cfg.save()
        return {"ok": True, "restart_needed": restart, "server_restart_needed": game_text}

    @app.post("/api/map/passphrase", dependencies=[A])
    def new_map_passphrase():
        """A new shared map passphrase: map sessions end now; the game shows it after a server restart."""
        return {"map_passphrase": cfg.new_map_passphrase(), "server_restart_needed": True}

    @app.post("/api/token/reset", dependencies=[A])
    def reset_token(response: Response):
        tok = cfg.new_token()
        response.set_cookie("rm_token", tok, httponly=True, samesite="strict", max_age=3600 * 24 * 180)
        return {"token": tok}

    @app.get("/api/system", dependencies=[A])
    def system():
        """OS, LAN addresses and firewall instructions for the setup screen."""
        import ipaddress
        import platform
        import socket
        ips = set()
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ips.add(info[4][0])
        except OSError:
            pass
        try:  # the address used for outgoing traffic (no packet is sent for UDP connect)
            s_ = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s_.connect(("192.0.2.1", 9))
            ips.add(s_.getsockname()[0])
            s_.close()
        except OSError:
            pass
        lan = sorted(ip for ip in ips if ipaddress.ip_address(ip).is_private and not ip.startswith("127."))
        nets = sorted({str(ipaddress.ip_network(ip + "/24", strict=False)) for ip in lan}) or ["192.168.0.0/24"]
        osname = platform.system()
        if osname == "Windows":
            fw = ["初回起動時の「Windows セキュリティの重要な警告」で、プライベート ネットワークだけを許可してください。",
                  "許可し忘れた場合: 管理者の PowerShell で次を実行:",
                  "New-NetFirewallRule -DisplayName RegionMap-BDS-TCP -Direction Inbound -Protocol TCP -LocalPort 19132 -Profile Private -Action Allow",
                  "New-NetFirewallRule -DisplayName RegionMap-BDS-UDP -Direction Inbound -Protocol UDP -LocalPort 7551,19140-19149 -Profile Private -Action Allow",
                  f"New-NetFirewallRule -DisplayName RegionMap-Web -Direction Inbound -Protocol TCP -LocalPort {cfg.port} -Profile Private -Action Allow"]
        else:
            n = nets[0]
            fw = [f"sudo ufw allow from {n} to any port 19132 proto tcp",
                  f"sudo ufw allow from {n} to any port 7551 proto udp",
                  f"sudo ufw allow from {n} to any port 19140:19149 proto udp",
                  f"sudo ufw allow from {n} to any port {cfg.port} proto tcp",
                  "sudo ufw enable"]
        return {"os": osname, "lan_ips": lan, "networks": nets, "port": cfg.port, "firewall": fw}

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

    # ------------------------------------------------------------ projects
    def project_from_body(body):
        """Build a Project from dashboard input (region spec + params + game)."""
        reg = body["region"]
        params = P.resolve(body.get("params"), body.get("preset"))
        e = est.estimate(reg, params, cfg.workers, cfg.budget_bytes, cfg.max_seconds)
        rd = dict(reg)
        rd["scale"] = e["scale"]
        rd["vertical"] = e["vertical"]
        rd.setdefault("projection", "tmerc")
        p = Project(name=body.get("name") or "World", region=Region.from_dict(rd), params=params,
                    preset=body.get("preset") or "satoyama", game=P.merge(DEFAULT_GAME, body.get("game")),
                    sources=body.get("sources") or {})
        return p

    @app.get("/api/projects", dependencies=[A])
    def list_projects():
        out = []
        for f in sorted(projects_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                out.append({"id": f.stem, "name": d.get("name"), "bbox": d["region"]["bbox"],
                            "updated": f.stat().st_mtime})
            except (OSError, ValueError, KeyError):
                continue
        return out

    @app.get("/api/projects/{pid}", dependencies=[A])
    def get_project(pid: str):
        f = projects_dir / f"{safe_name(pid)}.json"
        if not f.exists():
            raise HTTPException(404, "ありません")
        return json.loads(f.read_text(encoding="utf-8"))

    @app.put("/api/projects/{pid}", dependencies=[A])
    async def put_project(pid: str, request: Request):
        pid = safe_name(pid)
        body = await request.json()
        p = await asyncio.to_thread(project_from_body, body)
        d = p.to_dict()
        d["ui"] = body.get("ui", {})  # dashboard state (landmarks colours, map view ...)
        tmp = projects_dir / f"{pid}.json.tmp"
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(projects_dir / f"{pid}.json")
        return {"ok": True, "id": pid}

    @app.delete("/api/projects/{pid}", dependencies=[A])
    def delete_project(pid: str):
        f = projects_dir / f"{safe_name(pid)}.json"
        if f.exists():
            f.unlink()
        return {"ok": True}

    # ------------------------------------------------------------ jobs
    @app.get("/api/jobs", dependencies=[A])
    def list_jobs():
        return jobs.list()

    @app.post("/api/jobs", dependencies=[A])
    async def create_job(request: Request):
        body = await request.json()
        kind = body.get("kind", "preview")
        world = safe_name(body["world"]) if kind == "generate" else None
        p = await asyncio.to_thread(project_from_body, body)
        wstore = app.state.worlds
        if world and wstore is not None and wstore.exists(world):
            old = (wstore.meta(world).get("project") or {}).get("region")
            if old:
                try:
                    old_r = Region.from_dict(old)
                except ValueError:  # made in a mode that no longer exists (object mode)
                    old_r = None
                same = old_r is not None and old_r.coord_key() == p.region.coord_key()
                if body.get("area_bbox"):
                    if old_r is None:
                        raise HTTPException(409, f"「{world}」は今は作れない方式で作られています。範囲全体を作り直してください")
                    p.region = old_r  # partial regeneration must use the world's own coordinate system
                elif not same and not body.get("replace_region"):
                    raise HTTPException(409, f"「{world}」は別の範囲・縮尺で作られています。新しいワールド名にするか、"
                                             "そのワールドのプロジェクトを読み込んでから作り直してください")
        area = body.get("area")
        if area is not None:
            area = [int(v) for v in area][:4]
        elif body.get("area_bbox"):  # part of the region given in lat/lon (partial regeneration)
            import numpy as np
            s_, w_, n_, e_ = [float(v) for v in body["area_bbox"]]
            xs, zs = p.region.to_block(np.array([s_, s_, n_, n_]), np.array([w_, e_, w_, e_]))
            area = [int(np.floor(xs.min())), int(np.floor(zs.min())), int(np.ceil(xs.max())), int(np.ceil(zs.max()))]
            area = [max(area[0], p.region.X0), max(area[1], p.region.Z0), min(area[2], p.region.X1), min(area[3], p.region.Z1)]
            if area[2] <= area[0] or area[3] <= area[1]:
                raise HTTPException(400, "作り直す範囲が生成範囲の外です")
        try:
            j = jobs.submit(kind, p.to_dict(), area=area, world=world)
        except ValueError as ex:
            raise HTTPException(400, str(ex))
        return j.summary()

    def _job(jid):
        j = jobs.jobs.get(jid)
        if not j:
            raise HTTPException(404, "ジョブがありません")
        return j

    @app.get("/api/jobs/{jid}", dependencies=[A])
    def get_job(jid: str):
        return _job(jid).summary()

    @app.post("/api/jobs/{jid}/cancel", dependencies=[A])
    def cancel_job(jid: str):
        _job(jid)
        return jobs.cancel(jid).summary()

    @app.post("/api/jobs/{jid}/resume", dependencies=[A])
    def resume_job(jid: str):
        _job(jid)
        try:
            return jobs.resume(jid).summary()
        except ValueError as ex:
            raise HTTPException(400, str(ex))

    @app.delete("/api/jobs/{jid}", dependencies=[A])
    def delete_job(jid: str):
        try:
            jobs.delete(jid)
        except KeyError:
            raise HTTPException(404, "ジョブがありません")
        except ValueError as ex:
            raise HTTPException(400, str(ex))
        return {"ok": True}

    @app.get("/api/jobs/{jid}/preview.png", dependencies=[A])
    def job_preview(jid: str):
        p = _job(jid).dir / "preview.png"
        if not p.exists():
            raise HTTPException(404, "プレビューはまだありません")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{jid}/events", dependencies=[A])
    async def job_events(jid: str, request: Request, after: int = -1):
        j = _job(jid)

        async def gen():
            last = after
            yield f"event: summary\ndata: {json.dumps(j.summary(), ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    return
                with j.lock:
                    new = [e for e in j.events if e["seq"] > last]
                for e in new:
                    last = e["seq"]
                    yield f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n"
                if j.status in ("done", "failed", "cancelled", "interrupted") and not new:
                    yield f"event: end\ndata: {json.dumps(j.summary(), ensure_ascii=False)}\n\n"
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------ server / worlds (M5)
    if bds is not None:
        from .routes_server import register
        register(app, A, cfg, bds, worlds, jobs, safe_name)

    # ------------------------------------------------------------ static
    @app.exception_handler(HTTPException)
    async def http_err(request, exc):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    @app.middleware("http")
    async def no_stale_ui(request, call_next):
        """The dashboard files change with updates: make browsers revalidate them every time."""
        resp = await call_next(request)
        if not request.url.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-cache")
        return resp

    if STATIC.exists():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
