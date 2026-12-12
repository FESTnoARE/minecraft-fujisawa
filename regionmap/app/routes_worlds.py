"""HTTP routes for world browsing and management."""

import asyncio
import shutil
import tempfile
from pathlib import Path

from fastapi import File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from ..bds.worlds import WorldError


def register(app, A, cfg, worlds, jobs, safe_name):
    deps = [A]

    def err(ex):
        return HTTPException(400, str(ex))

    @app.get("/api/worlds", dependencies=deps)
    async def list_worlds():
        return await asyncio.to_thread(worlds.list)

    @app.get("/api/worlds/{name}/thumbnail.png", dependencies=deps)
    def world_thumb(name: str):
        p = worlds.path(safe_name(name)) / "regionmap_preview.png"
        if not p.exists():
            raise HTTPException(404, "サムネイルはありません")
        return FileResponse(p, media_type="image/png")

    @app.get("/api/worlds/{name}/meta", dependencies=deps)
    def world_meta(name: str):
        return worlds.meta(safe_name(name))

    @app.post("/api/worlds/{name}/activate", dependencies=deps)
    async def activate(name: str):
        if jobs.active() and jobs.active().world == name:
            raise HTTPException(409, "このワールドは生成中です")
        try:
            return await asyncio.to_thread(worlds.activate, safe_name(name))
        except (WorldError, RuntimeError) as ex:
            raise err(ex)

    @app.get("/api/worlds/{name}/export", dependencies=deps)
    async def export(name: str):
        name = safe_name(name)
        try:
            out = await asyncio.to_thread(worlds.export, name)
        except WorldError as ex:
            raise err(ex)
        return FileResponse(out, filename=f"{name}.mcworld", media_type="application/octet-stream",
                            background=BackgroundTask(shutil.rmtree, out.parent, True))

    @app.post("/api/worlds/import", dependencies=deps)
    async def import_world(file: UploadFile = File(...), name: str = None):
        tmpdir = Path(tempfile.mkdtemp(prefix="rm_upload_", dir=cfg.data))
        try:
            dest = tmpdir / "upload.zip"
            size = 0
            with open(dest, "wb") as out:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > 8e9:
                        raise HTTPException(413, "ファイルが大きすぎます")
                    out.write(chunk)
            try:
                n = await asyncio.to_thread(worlds.import_file, dest, safe_name(name) if name else None)
            except WorldError as ex:
                raise err(ex)
            return {"ok": True, "name": n}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @app.post("/api/worlds/{name}/copy", dependencies=deps)
    async def copy(name: str, request: Request):
        new = safe_name((await request.json()).get("new"))
        try:
            return {"name": await asyncio.to_thread(worlds.copy, safe_name(name), new)}
        except WorldError as ex:
            raise err(ex)

    @app.post("/api/worlds/{name}/rename", dependencies=deps)
    async def rename(name: str, request: Request):
        new = safe_name((await request.json()).get("new"))
        try:
            return {"name": await asyncio.to_thread(worlds.rename, safe_name(name), new)}
        except WorldError as ex:
            raise err(ex)

    @app.post("/api/worlds/{name}/delete", dependencies=deps)
    async def delete(name: str, request: Request):
        body = await request.json()
        if jobs.active() and jobs.active().world == name:
            raise HTTPException(409, "このワールドは生成中です")
        try:
            return await asyncio.to_thread(worlds.delete, safe_name(name), body.get("confirm"),
                                           bool(body.get("backup", True)))
        except WorldError as ex:
            raise err(ex)

    @app.get("/api/worlds/{name}/game", dependencies=deps)
    def get_game(name: str):
        return worlds.game(safe_name(name))

    @app.put("/api/worlds/{name}/game", dependencies=deps)
    async def put_game(name: str, request: Request):
        name = safe_name(name)
        if not worlds.exists(name):
            raise HTTPException(404, "ワールドがありません")
        return await asyncio.to_thread(worlds.set_game, name, await request.json())
