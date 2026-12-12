"""HTTP routes for world backups and restoration."""

import asyncio
from pathlib import Path

from fastapi import HTTPException, Request

from ..bds.worlds import WorldError


def register(app, A, worlds, safe_name):
    deps = [A]

    def err(ex):
        return HTTPException(400, str(ex))

    @app.get("/api/backups", dependencies=deps)
    def backups(world: str = None):
        return worlds.list_backups(world)

    @app.post("/api/worlds/{name}/backup", dependencies=deps)
    async def make_backup(name: str):
        try:
            p = await asyncio.to_thread(worlds.backup, safe_name(name), "manual")
        except WorldError as ex:
            raise err(ex)
        return {"file": p.name}

    @app.post("/api/backups/restore", dependencies=deps)
    async def restore(request: Request):
        b = await request.json()
        try:
            n = await asyncio.to_thread(worlds.restore, safe_name(b["world"]), Path(b["file"]).name,
                                        safe_name(b["as"]) if b.get("as") else None)
        except WorldError as ex:
            raise err(ex)
        return {"name": n}
