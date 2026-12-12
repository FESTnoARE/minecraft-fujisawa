"""Project persistence and generation-job HTTP endpoints."""

import asyncio
import json

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from .. import params as P
from ..region import Region
from .projects import ProjectNotFoundError, ProjectService, build_project


def register(app, A, cfg, jobs, worlds, safe_name):
    projects = ProjectService(cfg.data, safe_name)

    # ------------------------------------------------------------ projects
    @app.get("/api/projects", dependencies=[A])
    def list_projects():
        return projects.list_projects()

    @app.get("/api/projects/{pid}", dependencies=[A])
    def get_project(pid: str):
        try:
            return projects.get_project(pid)
        except ProjectNotFoundError:
            raise HTTPException(404, "ありません")

    @app.put("/api/projects/{pid}", dependencies=[A])
    async def put_project(pid: str, request: Request):
        body = await request.json()
        project = await asyncio.to_thread(build_project, body, cfg)
        return projects.save_project(pid, project, body.get("ui", {}))

    @app.delete("/api/projects/{pid}", dependencies=[A])
    def delete_project(pid: str):
        return projects.delete_project(pid)

    # ------------------------------------------------------------ jobs
    @app.get("/api/jobs", dependencies=[A])
    def list_jobs():
        return jobs.list()

    @app.post("/api/jobs", dependencies=[A])
    async def create_job(request: Request):
        body = await request.json()
        kind = body.get("kind", "preview")
        world = safe_name(body["world"]) if kind == "generate" else None
        project = await asyncio.to_thread(build_project, body, cfg)
        wstore = app.state.worlds
        if world and wstore is not None and wstore.exists(world):
            old = (wstore.meta(world).get("project") or {}).get("region")
            if old:
                try:
                    old_region = Region.from_dict(old)
                except ValueError:  # made in a mode that no longer exists (object mode)
                    old_region = None
                same = old_region is not None and old_region.coord_key() == project.region.coord_key()
                if body.get("area_bbox"):
                    if old_region is None:
                        raise HTTPException(409, f"「{world}」は今は作れない方式で作られています。範囲全体を作り直してください")
                    project.region = old_region  # partial regeneration must use the world's own coordinate system
                elif not same and not body.get("replace_region"):
                    raise HTTPException(409, f"「{world}」は別の範囲・縮尺で作られています。新しいワールド名にするか、"
                                             "そのワールドのプロジェクトを読み込んでから作り直してください")
        area = body.get("area")
        if area is not None:
            area = [int(v) for v in area][:4]
        elif body.get("area_bbox"):  # part of the region given in lat/lon (partial regeneration)
            import numpy as np
            south, west, north, east = [float(v) for v in body["area_bbox"]]
            xs, zs = project.region.to_block(
                np.array([south, south, north, north]),
                np.array([west, east, west, east]),
            )
            area = [
                int(np.floor(xs.min())), int(np.floor(zs.min())),
                int(np.ceil(xs.max())), int(np.ceil(zs.max())),
            ]
            area = [
                max(area[0], project.region.X0), max(area[1], project.region.Z0),
                min(area[2], project.region.X1), min(area[3], project.region.Z1),
            ]
            if area[2] <= area[0] or area[3] <= area[1]:
                raise HTTPException(400, "作り直す範囲が生成範囲の外です")
        try:
            job = jobs.submit(kind, project.to_dict(), area=area, world=world)
        except ValueError as ex:
            raise HTTPException(400, str(ex))
        return job.summary()

    def _job(jid):
        job = jobs.jobs.get(jid)
        if not job:
            raise HTTPException(404, "ジョブがありません")
        return job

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
        path = _job(jid).dir / "preview.png"
        if not path.exists():
            raise HTTPException(404, "プレビューはまだありません")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{jid}/events", dependencies=[A])
    async def job_events(jid: str, request: Request, after: int = -1):
        job = _job(jid)

        async def gen():
            last = after
            yield f"event: summary\\ndata: {json.dumps(job.summary(), ensure_ascii=False)}\\n\\n"
            while True:
                if await request.is_disconnected():
                    return
                with job.lock:
                    new = [event for event in job.events if event["seq"] > last]
                for event in new:
                    last = event["seq"]
                    yield f"event: {event['type']}\\ndata: {json.dumps(event, ensure_ascii=False)}\\n\\n"
                if job.status in ("done", "failed", "cancelled", "interrupted") and not new:
                    yield f"event: end\\ndata: {json.dumps(job.summary(), ensure_ascii=False)}\\n\\n"
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(
            gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
