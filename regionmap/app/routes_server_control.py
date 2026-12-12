"""HTTP routes for Bedrock server control and logs."""

import asyncio
import json

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse


def register(app, A, bds, worlds):
    deps = [A]

    def err(ex):
        return HTTPException(400, str(ex))

    @app.get("/api/server", dependencies=deps)
    def server_status():
        return bds.status()

    @app.post("/api/server/start", dependencies=deps)
    async def server_start():
        try:
            name = bds.active_world()
            if name and worlds.exists(name):
                worlds.apply_properties(name)
            return await asyncio.to_thread(bds.start)
        except RuntimeError as ex:
            raise err(ex)

    @app.post("/api/server/stop", dependencies=deps)
    async def server_stop(force: bool = False):
        r = await asyncio.to_thread(bds.stop, 30, force)
        return {"result": r, **bds.status()}

    @app.post("/api/server/restart", dependencies=deps)
    async def server_restart():
        r = await asyncio.to_thread(bds.stop, 30, False)
        if r != "stopped":
            return {"result": r, **bds.status()}
        try:
            name = bds.active_world()
            if name and worlds.exists(name):
                worlds.apply_properties(name)
            await asyncio.to_thread(bds.start)
        except RuntimeError as ex:
            raise err(ex)
        return {"result": "restarted", **bds.status()}

    @app.post("/api/server/command", dependencies=deps)
    async def server_command(request: Request):
        body = await request.json()
        try:
            bds.command(body.get("command", ""))
        except RuntimeError as ex:
            raise err(ex)
        return {"ok": True}

    @app.get("/api/server/logs", dependencies=deps)
    async def server_logs(request: Request, after: int = 0):
        async def gen():
            last = after
            if last <= 0:
                hist = bds.logs_since(0)[-200:]
                last = hist[0][0] - 1 if hist else 0
            while True:
                if await request.is_disconnected():
                    return
                for s, t, line in bds.logs_since(last):
                    last = s
                    yield f"event: line\\ndata: {json.dumps({'seq': s, 't': t, 'line': line}, ensure_ascii=False)}\\n\\n"
                yield f"event: status\\ndata: {json.dumps(bds.status(), ensure_ascii=False)}\\n\\n"
                await asyncio.sleep(1.0)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
