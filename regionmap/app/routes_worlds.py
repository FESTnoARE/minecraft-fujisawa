"""HTTP routes for world browsing and management."""

import asyncio
import shutil
import tempfile
import shutil
from pathlib import Path

from fastapi import File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from ..bds.worlds import WorldError

MAX_WORLD_UPLOAD_BYTES = 8 * 1024**3
UPLOAD_FREE_SPACE_RESERVE = 512 * 1024**2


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
    async def import_world(request: Request, file: UploadFile = File(...), name: str = None):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_WORLD_UPLOAD_BYTES + 1024 * 1024:
                    raise HTTPException(413, "ファイルが大きすぎます")
            except ValueError:
                raise HTTPException(400, "Content-Length が不正です")
        if shutil.disk_usage(cfg.data).free < UPLOAD_FREE_SPACE_RESERVE:
            raise HTTPException(507, "ディスクの空き容量が不足しています")
        if not worlds.import_slots.acquire(blocking=False):
            raise HTTPException(429, "別のワールドをインポート中です。完了してから再試行してください")
        tmpdir = None
        try:
            tmpdir = Path(tempfile.mkdtemp(prefix="rm_upload_", dir=cfg.data))
            dest = tmpdir / "upload.zip"
            size = 0
            with open(dest, "wb") as out:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_WORLD_UPLOAD_BYTES:
                        raise HTTPException(413, "ファイルが大きすぎます")
                    if shutil.disk_usage(tmpdir).free < len(chunk) + UPLOAD_FREE_SPACE_RESERVE:
                        raise HTTPException(507, "アップロード中にディスクの空き容量が不足しました")
                    out.write(chunk)
            try:
                n = await asyncio.to_thread(worlds.import_file, dest, safe_name(name) if name else None)
            except WorldError as ex:
                raise err(ex)
            return {"ok": True, "name": n}
        finally:
            await file.close()
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)
            worlds.import_slots.release()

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
