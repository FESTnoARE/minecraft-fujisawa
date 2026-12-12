"""Application service for project construction and JSON persistence."""

import json
from pathlib import Path

from .. import estimate as est
from .. import params as P
from ..project import DEFAULT_GAME, Project
from ..region import Region


class ProjectNotFoundError(LookupError):
    """Raised when a requested project does not exist."""


def build_project(body, cfg):
    """Build a validated Project from dashboard input (region, params and game)."""
    reg = body["region"]
    params = P.resolve(body.get("params"), body.get("preset"))
    estimate = est.estimate(reg, params, cfg.workers, cfg.budget_bytes, cfg.max_seconds)
    region_data = dict(reg)
    region_data["scale"] = estimate["scale"]
    region_data["vertical"] = estimate["vertical"]
    region_data.setdefault("projection", "tmerc")
    return Project(
        name=body.get("name") or "World",
        region=Region.from_dict(region_data),
        params=params,
        preset=body.get("preset") or "satoyama",
        game=P.merge(DEFAULT_GAME, body.get("game")),
        sources=body.get("sources") or {},
    )


class ProjectService:
    """Own project-file lifecycle independently of HTTP routing."""

    def __init__(self, data_dir, safe_name):
        self.projects_dir = Path(data_dir) / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.safe_name = safe_name

    def _path(self, project_id):
        return self.projects_dir / f"{self.safe_name(project_id)}.json"

    def list_projects(self):
        projects = []
        for path in sorted(self.projects_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                projects.append({
                    "id": path.stem,
                    "name": data.get("name"),
                    "bbox": data["region"]["bbox"],
                    "updated": path.stat().st_mtime,
                })
            except (OSError, ValueError, KeyError):
                continue
        return projects

    def get_project(self, project_id):
        path = self._path(project_id)
        if not path.exists():
            raise ProjectNotFoundError(project_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def save_project(self, project_id, project, ui=None):
        path = self._path(project_id)
        data = project.to_dict()
        data["ui"] = ui or {}
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        temporary.replace(path)
        return {"ok": True, "id": path.stem}

    def delete_project(self, project_id):
        path = self._path(project_id)
        if path.exists():
            path.unlink()
        return {"ok": True}
