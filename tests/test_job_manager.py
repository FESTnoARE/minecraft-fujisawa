import time
from pathlib import Path

from regionmap.app import jobs as jobs_module
from regionmap.app.jobs import Job, JobManager


def test_job_event_sequence_stays_monotonic_after_buffer_trim(tmp_path):
    job = Job("job", "preview", {"name": "demo"}, dir=tmp_path)
    for index in range(5005):
        job.emit("log", msg=str(index))

    seqs = [event["seq"] for event in job.events]
    assert len(seqs) == 4004
    assert seqs == list(range(1001, 5005))
    assert job.event_seq == 5004


def test_job_retention_bounds_terminal_history_and_preserves_active(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_module, "JOB_RETENTION_SECONDS", 1000)
    monkeypatch.setattr(jobs_module, "JOB_MAX_TERMINAL", 2)
    manager = JobManager(type("Config", (), {"data": Path(tmp_path)})())

    jobs = []
    for jid, finished in (("old", 700), ("middle", 800), ("new", 900)):
        job = Job(jid, "preview", {"name": jid}, dir=manager.root / jid)
        job.status = "done"
        job.created = finished
        job.finished = finished
        job.save()
        manager.jobs[jid] = job
        jobs.append(job)

    active = Job("active", "generate", {"name": "active"}, dir=manager.root / "active")
    active.status = "running"
    active.created = active.finished = 500
    active.save()
    manager.jobs[active.id] = active

    manager._prune_terminal_jobs(now=1000)

    assert set(manager.jobs) == {"middle", "new", "active"}
    assert not (manager.root / "old").exists()
    assert (manager.root / "active" / "job.json").exists()


def test_queued_cancellation_triggers_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_module, "JOB_RETENTION_SECONDS", 10)
    monkeypatch.setattr(jobs_module, "JOB_MAX_TERMINAL", 10)
    manager = JobManager(type("Config", (), {"data": Path(tmp_path)})())
    job = Job("expired", "preview", {"name": "expired"}, dir=manager.root / "expired")
    job.status = "queued"
    job.created = 1
    job.save()
    manager.jobs[job.id] = job

    manager.cancel(job.id)

    assert job.id not in manager.jobs
    assert not job.dir.exists()
