"""Application service for executing a persisted generation job.

Queue state, retry policy and event delivery belong to JobManager. This module
owns the use-case boundary between serialized job input and the generation
pipeline / managed Bedrock world.
"""
from .. import pipeline
from ..project import Project


def execute_generation(job, cfg, hooks, *, log, progress):
    """Run one preview or generation job and return the pipeline result."""
    project = Project.from_dict(job.project)
    world_path = None
    before_commit = after_commit = None
    if job.kind == "generate":
        world_path = hooks["world_path"](job.world)
        if "before_commit" in hooks:
            before_commit = lambda: hooks["before_commit"](job.world)
        if "after_commit" in hooks:
            after_commit = lambda: hooks["after_commit"](job.world)

    result = pipeline.run(
        project, job.dir, world_path=world_path, area=job.area,
        workers=cfg.workers, preview=True, log=log, progress=progress,
        cancel=job.cancel, level_name=job.world,
        before_commit=before_commit, after_commit=after_commit,
    )
    if job.kind == "generate" and "on_generated" in hooks:
        hooks["on_generated"](job.world, project, result)
    return result
