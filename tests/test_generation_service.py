from pathlib import Path
from types import SimpleNamespace

from regionmap.app import generation


def test_preview_execution_delegates_to_pipeline(monkeypatch, tmp_path):
    project = object()
    calls = {}

    monkeypatch.setattr(generation.Project, "from_dict", lambda value: project)

    def run(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return {"tiles": 2}

    monkeypatch.setattr(generation.pipeline, "run", run)
    job = SimpleNamespace(project={"name": "demo"}, kind="preview", dir=tmp_path, area=None,
                          world=None, cancel=object())
    cfg = SimpleNamespace(workers=4)
    log, progress = lambda message: None, lambda *args: None

    result = generation.execute_generation(job, cfg, {}, log=log, progress=progress)

    assert result == {"tiles": 2}
    assert calls["args"] == (project, tmp_path)
    assert calls["kwargs"]["workers"] == 4
    assert calls["kwargs"]["log"] is log
    assert calls["kwargs"]["progress"] is progress
    assert calls["kwargs"]["cancel"] is job.cancel
    assert calls["kwargs"]["world_path"] is None


def test_generation_execution_uses_world_hooks(monkeypatch, tmp_path):
    project = object()
    calls = []
    monkeypatch.setattr(generation.Project, "from_dict", lambda value: project)

    def run(*args, **kwargs):
        calls.append(kwargs)
        kwargs["before_commit"]()
        kwargs["after_commit"]()
        return {"ok": True}

    monkeypatch.setattr(generation.pipeline, "run", run)
    job = SimpleNamespace(project={}, kind="generate", dir=tmp_path, area=(0, 0, 1, 1),
                          world="Fujisawa", cancel=object())
    cfg = SimpleNamespace(workers=2)
    hooks = {
        "world_path": lambda name: Path("/worlds") / name,
        "before_commit": lambda name: calls.append(("before", name)),
        "after_commit": lambda name: calls.append(("after", name)),
    }

    result = generation.execute_generation(job, cfg, hooks, log=lambda _: None, progress=lambda *_: None)

    assert result == {"ok": True}
    assert calls[0]["world_path"] == Path("/worlds/Fujisawa")
    assert ("before", "Fujisawa") in calls
    assert ("after", "Fujisawa") in calls
