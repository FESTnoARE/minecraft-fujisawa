"""Project persistence and generation-job HTTP endpoints."""

import asyncio
import json

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from .job_submission import JobSubmissionError, prepare_job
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
        try:
            submission = await asyncio.to_thread(
                prepare_job, body, cfg, app.state.worlds, safe_name
            )
        except JobSubmissionError as ex:
            raise HTTPException(ex.status_code, str(ex))

        try:
            job = jobs.submit(
                submission["kind"], submission["project"],
                area=submission["area"], world=submission["world"],
            )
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
            yield f"event: summary\ndata: {json.dumps(job.summary(), ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    return
                with job.lock:
                    oldest = job.events[0]["seq"] if job.events else job.event_seq + 1
                    latest = job.event_seq
                    stale_cursor = last < oldest - 1 or last > latest
                    if stale_cursor:
                        last = oldest - 1 if last < oldest - 1 else latest
                        reset_summary = job.summary()
                    else:
                        reset_summary = None
                    new = [event for event in job.events if event["seq"] > last]
                if reset_summary is not None:
                    yield f"event: reset\\ndata: {json.dumps(reset_summary, ensure_ascii=False)}\\n\\n"
                for event in new:
                    last = event["seq"]
                    yield f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                if job.status in ("done", "failed", "cancelled", "interrupted") and not new:
                    yield f"event: end\ndata: {json.dumps(job.summary(), ensure_ascii=False)}\n\n"
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(
            gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
