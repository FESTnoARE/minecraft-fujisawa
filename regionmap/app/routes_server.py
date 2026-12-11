"""Routes for the Bedrock server, worlds, backups and BDS updates."""

import asyncio
import json
import shutil
import tempfile
from pathlib import Path

from fastapi import File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask

from ..bds.worlds import WorldError


def register(app, A, cfg, bds, worlds, jobs, safe_name):
    deps = [A]

    def err(ex):
        return HTTPException(400, str(ex))

    # ------------------------------------------------------------ server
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
                for s, t, l in bds.logs_since(last):
                    last = s
                    yield f"event: line\ndata: {json.dumps({'seq': s, 't': t, 'line': l}, ensure_ascii=False)}\n\n"
                yield f"event: status\ndata: {json.dumps(bds.status(), ensure_ascii=False)}\n\n"
                await asyncio.sleep(1.0)

        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------ worlds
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

    # ------------------------------------------------------------ backups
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

    # ------------------------------------------------------------ BDS install / update (M6)
    from ..bds import installer

    @app.get("/api/bds/updates", dependencies=deps)
    async def bds_updates():
        try:
            return await asyncio.to_thread(installer.check, bds.status().get("version"))
        except Exception as ex:
            raise HTTPException(502, f"更新の確認に失敗しました: {ex}")

    @app.post("/api/bds/install", dependencies=deps)
    async def bds_install(request: Request):
        body = await request.json()
        if not body.get("accept_eula"):
            raise HTTPException(400, "Minecraft EULA とプライバシーポリシーへの同意が必要です")
        try:
            return await asyncio.to_thread(installer.install_or_update, cfg, bds, worlds)
        except Exception as ex:
            raise HTTPException(500, f"インストール / 更新に失敗しました: {ex}")
