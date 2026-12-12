"""Application service for preparing generation-job submissions."""

from ..region import Region
from .projects import build_project


class JobSubmissionError(ValueError):
    """A submission rejected by domain rules, with its HTTP status."""

    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


def prepare_job(body, cfg, worlds, safe_name):
    """Validate submission context and calculate the requested block area.

    This function deliberately does not enqueue work. It prepares the stable
    payload consumed by JobManager, leaving queue lifecycle to that component.
    """
    kind = body.get("kind", "preview")
    world = safe_name(body["world"]) if kind == "generate" else None
    project = build_project(body, cfg)

    if world and worlds is not None and worlds.exists(world):
        old = (worlds.meta(world).get("project") or {}).get("region")
        if old:
            try:
                old_region = Region.from_dict(old)
            except ValueError:  # legacy world created with a removed region mode
                old_region = None
            same = old_region is not None and old_region.coord_key() == project.region.coord_key()
            if body.get("area_bbox"):
                if old_region is None:
                    raise JobSubmissionError(
                        f"「{world}」は今は作れない方式で作られています。範囲全体を作り直してください",
                        409,
                    )
                # Partial regeneration must use the world's own coordinate system.
                project.region = old_region
            elif not same and not body.get("replace_region"):
                raise JobSubmissionError(
                    f"「{world}」は別の範囲・縮尺で作られています。新しいワールド名にするか、"
                    "そのワールドのプロジェクトを読み込んでから作り直してください",
                    409,
                )

    area = body.get("area")
    if area is not None:
        area = [int(value) for value in area][:4]
    elif body.get("area_bbox"):
        import numpy as np

        south, west, north, east = [float(value) for value in body["area_bbox"]]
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
            raise JobSubmissionError("作り直す範囲が生成範囲の外です", 400)

    return {
        "kind": kind,
        "world": world,
        "project": project.to_dict(),
        "area": area,
    }
