"""Register server, world, backup and BDS routes."""

from .routes_backups import register as register_backup_routes
from .routes_bds import register as register_bds_routes
from .routes_server_control import register as register_server_control_routes
from .routes_worlds import register as register_world_routes


def register(app, A, cfg, bds, worlds, jobs, safe_name):
    """Keep the original registration entry point while delegating by domain."""
    register_server_control_routes(app, A, bds, worlds)
    register_world_routes(app, A, cfg, worlds, jobs, safe_name)
    register_backup_routes(app, A, worlds, safe_name)
    register_bds_routes(app, A, cfg, bds, worlds)
