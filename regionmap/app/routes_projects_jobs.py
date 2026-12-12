"""Project persistence and generation-job HTTP endpoints."""

import asyncio
import json
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from .. import estimate as est
from .. import params as P
from ..project import DEFAULT_GAME, Project
from ..region import Region


def register(app, A, cfg, jobs, worlds, safe_name):
    projects_dir = cfg.data / "projects"
    projects_dir.mkdir(parents=True, exist_ok=True)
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


