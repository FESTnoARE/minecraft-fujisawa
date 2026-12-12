"""FastAPI application: REST + SSE for the dashboard."""

import re
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from fastapi.staticfiles import StaticFiles

from .config import AppConfig
from .jobs import JobManager

STATIC = Path(__file__).resolve().parent / "static"
NAME_RE = re.compile(r"^[A-Za-z0-9぀-ヿ一-鿿_\- ]{1,48}$")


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

    # ------------------------------------------------------------ feature routes
    from .routes_map import register as register_map_routes
    from .routes_projects_jobs import register as register_project_job_routes

    register_map_routes(app, A, cfg)
    register_project_job_routes(app, A, cfg, jobs, worlds, safe_name)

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
