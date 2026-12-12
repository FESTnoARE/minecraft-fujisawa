"""Application-level dependency composition."""

from dataclasses import dataclass

from .config import AppConfig
from .jobs import JobManager
from .session import SessionService


@dataclass(frozen=True)
class AppServices:
    """Long-lived services and integrations shared by HTTP routes."""

    cfg: AppConfig
    sessions: SessionService
    jobs: JobManager
    bds: object = None
    worlds: object = None


def build_app_services(cfg: AppConfig, bds=None, worlds=None) -> AppServices:
    """Construct application services once, keeping wiring out of the app factory."""
    hooks = worlds.job_hooks() if worlds is not None else {}
    return AppServices(
        cfg=cfg,
        sessions=SessionService(cfg),
        jobs=JobManager(cfg, hooks),
        bds=bds,
        worlds=worlds,
    )
