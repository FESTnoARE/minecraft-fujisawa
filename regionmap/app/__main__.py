"""Start the RegionMap backend:  python -m regionmap.app [--host H] [--port P] [--data DIR]"""

import argparse
import asyncio
import os
import signal
import sys


class _QuietServer:
    """uvicorn server that leaves the signals to the main server (two servers, one Ctrl+C)."""

    def __new__(cls, config):
        import contextlib

        import uvicorn

        class Quiet(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):
                yield

            def install_signal_handlers(self):
                pass

        return Quiet(config)


def main():
    ap = argparse.ArgumentParser(prog="regionmap")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--data", help="data folder (default: ./data)")
    ap.add_argument("--bds", help="Bedrock Dedicated Server folder (default: ./server)")
    ap.add_argument("--reset-token", action="store_true")
    ap.add_argument("--no-server", action="store_true", help="do not manage BDS")
    args = ap.parse_args()

    if args.data:
        os.environ["REGIONMAP_DATA"] = os.path.abspath(args.data)
    from .config import AppConfig
    cfg = AppConfig.load(args.data)
    if args.reset_token or not cfg.token_hash or not cfg.token_plain():
        cfg.new_token()
    if not cfg.map_passphrase:
        cfg.new_map_passphrase()
    cfg.save()
    # command-line options apply to this run only (not written to config.json)
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.bds:
        cfg.bds_dir = os.path.abspath(args.bds)

    bds = worlds = None
    if not args.no_server:
        from ..bds.manager import BDSManager
        from ..bds.worlds import WorldStore
        bds = BDSManager(cfg)
        worlds = WorldStore(cfg, bds)
    from .server import create_app
    app = create_app(cfg, bds, worlds)

    import uvicorn
    host_shown = "localhost" if cfg.host in ("0.0.0.0", "127.0.0.1") else cfg.host
    print(f"RegionMap: http://{host_shown}:{cfg.port}/  (token in {cfg.data / 'token.txt'})", flush=True)
    if bds is not None and cfg.autostart_server:
        try:
            bds.start()
        except Exception as ex:  # keep the dashboard usable even if BDS can't start
            print(f"BDS autostart failed: {ex}", flush=True)
    # open dashboard streams (server log, job progress) never end by themselves: do not wait for them
    # on exit, or the app (and its BDS, holding the world open) stays behind after stop.cmd
    config = uvicorn.Config(app, host=cfg.host, port=cfg.port, log_level="warning", access_log=False,
                            timeout_graceful_shutdown=3)
    server = uvicorn.Server(config)
    public = None
    if cfg.map_on:  # the public map page, on its own port (publicmap.py)
        from .publicmap import create_public_app
        public = _QuietServer(uvicorn.Config(create_public_app(cfg, bds, worlds), host=cfg.host, port=cfg.map_port,
                                             log_level="warning", access_log=False, timeout_graceful_shutdown=3))
        print(f"Public map: http://{host_shown}:{cfg.map_port}/  (passphrase: {cfg.map_passphrase})", flush=True)

    def shutdown(*_):
        if bds is not None:
            bds.shutting_down = True
        server.should_exit = True
        if public is not None:
            public.should_exit = True

    app.state.shutdown = shutdown  # POST /api/shutdown (stop.cmd)
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, shutdown)
    async def serve():
        side = asyncio.create_task(public.serve()) if public is not None else None
        try:
            await server.serve()
        finally:
            if side is not None:
                public.should_exit = True
                await side

    try:
        asyncio.run(serve())
    finally:
        if bds is not None:
            bds.shutting_down = True
            print("stopping Bedrock server ...", flush=True)
            if bds.stop(timeout=30) != "stopped":
                bds.stop(timeout=10, force=True)
            if worlds is not None:
                worlds.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
