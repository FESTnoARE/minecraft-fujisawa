"""FastAPI application: REST + SSE for the dashboard."""

import asyncio
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .app_services import build_app_services
from .config import AppConfig
from .configuration import ConfigurationError, update_config
from .system_info import get_system_info
from .validation import safe_name

STATIC = Path(__file__).resolve().parent / "static"


def create_app(cfg: AppConfig = None, bds=None, worlds=None):
    cfg = cfg or AppConfig.load()
    if not cfg.token_hash:
        cfg.new_token()
    services = build_app_services(cfg, bds, worlds)
    sessions, jobs = services.sessions, services.jobs
    app = FastAPI(title="RegionMap", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.cfg = cfg
    app.state.services = services
    app.state.jobs, app.state.bds, app.state.worlds = jobs, bds, worlds
    app.state.shutdown = None  # set by __main__: stops the app (and BDS, saving the world)

    # ------------------------------------------------------------ auth
    def authed(request: Request):
        try:
            return sessions.authenticate(
                cookie_token=request.cookies.get("rm_token"),
                authorization=request.headers.get("authorization", ""),
                method=request.method,
                origin=request.headers.get("origin"),
                host=request.headers.get("host"),
            )
        except Exception as ex:
            from .session import SessionError

            if isinstance(ex, SessionError):
                raise HTTPException(ex.status_code, str(ex))
            raise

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
        if not sessions.accepts_login(tok):
            await asyncio.sleep(0.5)
            raise HTTPException(401, "トークンが違います")
        response.set_cookie("rm_token", tok, httponly=True, samesite="strict", max_age=3600 * 24 * 180)
        return {"ok": True}

    @app.post("/api/logout")
    def logout(response: Response):
        response.delete_cookie("rm_token")
        return {"ok": True}

    @app.get("/api/session", dependencies=[A])
    def session():
        return sessions.dashboard_session()

    @app.put("/api/config", dependencies=[A])
    async def put_config(request: Request):
        body = await request.json()
        try:
            return update_config(cfg, body)
        except ConfigurationError as ex:
            raise HTTPException(400, str(ex))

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
        return get_system_info(cfg)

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
