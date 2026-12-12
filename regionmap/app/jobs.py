"""Job queue: one generation job at a time, persisted under <data>/jobs/<id>/job.json."""

import json
import queue
import threading
import time
import traceback
import uuid
from pathlib import Path

from .generation import execute_generation

STATES = ("queued", "running", "done", "failed", "cancelled", "interrupted")
JOB_RETENTION_SECONDS = 90 * 24 * 60 * 60
JOB_MAX_TERMINAL = 200


class Job:
    def __init__(self, jid, kind, project, area=None, world=None, dir=None):
        self.id = jid
        self.kind = kind  # preview | generate
        self.project = project  # dict
        self.area = area
        self.world = world  # world folder name (generate)
        self.dir = Path(dir)
        self.status = "queued"
        self.progress = [0, 0]
        self.eta = None
        self.result = None
        self.error = None
        self.created = time.time()
        self.started = None
        self.finished = None
        self.events = []  # bounded replay buffer
        self.event_seq = -1  # monotonic for the lifetime of this process
        self.cancel = threading.Event()
        self.lock = threading.Lock()

    def emit(self, typ, **data):
        with self.lock:
            self.event_seq += 1
            self.events.append({"seq": self.event_seq, "type": typ, "t": time.time(), **data})
            if len(self.events) > 5000:
                self.events = self.events[-4000:]

    def summary(self):
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": self.progress, "eta": self.eta,
                "result": self.result, "error": self.error, "created": self.created, "started": self.started,
                "finished": self.finished, "world": self.world, "area": self.area,
                "name": self.project.get("name"), "mode": (self.project.get("region") or {}).get("mode", "area")}

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        d = self.summary()
        d["project"] = self.project
        tmp = self.dir / "job.json.tmp"
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.dir / "job.json")


class JobManager:
    def __init__(self, cfg, hooks=None):
        self.cfg = cfg
        self.root = cfg.data / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.q = queue.Queue()
        self.hooks = hooks or {}  # world_path(name) -> Path, before_commit(name), after_commit(name)
        self._load()
        self._prune_terminal_jobs()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="jobs")
        self.thread.start()

    def _load(self):
        for p in sorted(self.root.glob("*/job.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            j = Job(d["id"], d["kind"], d["project"], d.get("area"), d.get("world"), p.parent)
            for k in ("status", "progress", "result", "error", "created", "started", "finished"):
                setattr(j, k, d.get(k, getattr(j, k)))
            if j.status in ("queued", "running"):
                j.status = "interrupted"  # the app stopped while it was running; can be resumed
                j.save()
            self.jobs[j.id] = j


    def _prune_terminal_jobs(self, now=None):
        """Bound persisted and in-memory history without touching queued/running work."""
        import shutil

        now = time.time() if now is None else now
        terminal = [
            job for job in self.jobs.values()
            if job.status not in ("queued", "running")
        ]
        terminal.sort(key=lambda job: (job.finished or job.created, job.created), reverse=True)
        keep = set()
        for index, job in enumerate(terminal):
            age = now - (job.finished or job.created)
            if index < JOB_MAX_TERMINAL and age <= JOB_RETENTION_SECONDS:
                keep.add(job.id)
        for job in terminal:
            if job.id in keep:
                continue
            target = job.dir.resolve()
            if target.parent != self.root.resolve():
                continue
            shutil.rmtree(target, ignore_errors=True)
            self.jobs.pop(job.id, None)

    def submit(self, kind, project_dict, area=None, world=None):
        if kind not in ("preview", "generate"):
            raise ValueError("kind must be preview or generate")
        if kind == "generate" and not world:
            raise ValueError("world name required")
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        j = Job(jid, kind, project_dict, area, world, self.root / jid)
        j.save()
        self.jobs[jid] = j
        j.emit("status", status="queued")
        self.q.put(jid)
        return j

    def resume(self, jid):
        j = self.jobs[jid]
        if j.status not in ("interrupted", "failed", "cancelled"):
            raise ValueError(f"job is {j.status}")
        j.status, j.error, j.cancel = "queued", None, threading.Event()
        j.save()
        j.emit("status", status="queued")
        self.q.put(jid)
        return j

    def cancel(self, jid):
        j = self.jobs[jid]
        j.cancel.set()
        if j.status == "queued":
            j.status = "cancelled"
            j.save()
            j.emit("status", status="cancelled")
            self._prune_terminal_jobs()
        return j

    def delete(self, jid):
        import shutil
        j = self.jobs.get(jid)
        if j is None:
            raise KeyError(jid)  # only registered jobs; never build a path from user input
        if j.status in ("queued", "running"):
            raise ValueError("job is active")
        target = j.dir.resolve()
        if target.parent != self.root.resolve():
            raise ValueError("invalid job folder")
        self.jobs.pop(jid, None)
        shutil.rmtree(target, ignore_errors=True)

    def list(self):
        return sorted((j.summary() for j in self.jobs.values()), key=lambda d: d["created"], reverse=True)

    def active(self):
        return next((j for j in self.jobs.values() if j.status == "running"), None)

    def _loop(self):
        while True:
            jid = self.q.get()
            j = self.jobs.get(jid)
            if j is None or j.status != "queued":
                continue
            self._run(j)

    def _run(self, j):
        j.status, j.started = "running", time.time()
        j.save()
        j.emit("status", status="running")
        try:
            def log(msg):
                j.emit("log", msg=str(msg))

            def progress(n, total, eta, tile=None):
                j.progress, j.eta = [n, total], eta
                j.emit("progress", done=n, total=total, eta=eta, tile=list(tile) if tile else None)

            j.result = execute_generation(j, self.cfg, self.hooks, log=log, progress=progress)
            j.status = "done"
        except Exception as ex:
            from .. import pipeline
            if isinstance(ex, (pipeline.Cancelled, InterruptedError)):
                j.status = "cancelled"
            else:
                j.status = "failed"
                j.error = f"{type(ex).__name__}: {ex}"
                j.emit("log", msg=traceback.format_exc())
        j.finished = time.time()
        j.save()
        j.emit("status", status=j.status, error=j.error, result=j.result)
        self._prune_terminal_jobs()
