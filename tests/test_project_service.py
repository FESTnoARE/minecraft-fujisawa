import json
import re
from types import SimpleNamespace

import pytest

from regionmap.app import projects as service


def safe_name(value):
    value = (value or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", value):
        raise ValueError("invalid name")
    return value


class FakeProject:
    def to_dict(self):
        return {
            "schema": 1,
            "name": "Test project",
            "region": {"bbox": [35.0, 139.0, 35.01, 139.01]},
        }


def test_project_service_save_get_list_and_delete(tmp_path):
    projects = service.ProjectService(tmp_path, safe_name)

    result = projects.save_project("sample", FakeProject(), {"zoom": 8})
    assert result == {"ok": True, "id": "sample"}

    saved = projects.get_project("sample")
    assert saved["name"] == "Test project"
    assert saved["ui"] == {"zoom": 8}
    listed = projects.list_projects()
    assert len(listed) == 1
    assert listed[0]["id"] == "sample"
    assert listed[0]["bbox"] == [35.0, 139.0, 35.01, 139.01]
    assert not (projects.projects_dir / "sample.json.tmp").exists()

    assert projects.delete_project("sample") == {"ok": True}
    assert projects.list_projects() == []


def test_project_service_missing_and_invalid_names(tmp_path):
    projects = service.ProjectService(tmp_path, safe_name)

    with pytest.raises(service.ProjectNotFoundError):
        projects.get_project("missing")
    assert projects.delete_project("missing") == {"ok": True}
    with pytest.raises(ValueError):
        projects.get_project("../outside")


def test_project_service_list_skips_corrupt_files(tmp_path):
    projects = service.ProjectService(tmp_path, safe_name)
    projects.save_project("valid", FakeProject())
    (projects.projects_dir / "broken.json").write_text("{", encoding="utf-8")

    assert [item["id"] for item in projects.list_projects()] == ["valid"]


def test_build_project_resolves_input_and_estimated_region(monkeypatch):
    monkeypatch.setattr(
        service.est, "estimate",
        lambda region, params, workers, budget, seconds: {
            "scale": 2.0,
            "vertical": {"base_y": -50},
        },
    )
    cfg = SimpleNamespace(workers=2, budget_bytes=1000, max_seconds=30)
    body = {
        "name": "Example",
        "region": {"bbox": [35.0, 139.0, 35.01, 139.01]},
        "preset": "city",
        "game": {"properties": {"gamemode": "survival"}},
        "sources": {"cache": "local"},
    }

    project = service.build_project(body, cfg)

    assert project.name == "Example"
    assert project.region.scale == 2.0
    assert project.region.vertical.base_y == -50
    assert project.preset == "city"
    assert project.game["properties"]["gamemode"] == "survival"
    assert project.sources == {"cache": "local"}


def test_build_project_defaults_match_dashboard_behavior(monkeypatch):
    monkeypatch.setattr(
        service.est, "estimate",
        lambda *args: {"scale": 1.0, "vertical": {}},
    )
    cfg = SimpleNamespace(workers=1, budget_bytes=1000, max_seconds=30)
    body = {"region": {"bbox": [35.0, 139.0, 35.01, 139.01]}}

    project = service.build_project(body, cfg)

    assert project.name == "World"
    assert project.preset == "satoyama"
    assert project.sources == {}
