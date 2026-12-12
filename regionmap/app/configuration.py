"""Application service for validating and applying dashboard configuration updates."""

import re


class ConfigurationError(ValueError):
    """A configuration update cannot be applied without changing its contract."""


_ALLOWED_FIELDS = {
    "tile_url": str,
    "workers": int,
    "budget_bytes": float,
    "max_seconds": float,
    "backup_keep": int,
    "backup_interval_h": float,
    "autostart_server": bool,
    "host": str,
    "language": str,
    "map_on": bool,
    "map_port": int,
    "map_url": str,
}


def update_config(cfg, body):
    """Apply a dashboard update, persist it, and report required restarts."""
    url = str(body.get("map_url", cfg.map_url) or "").strip()
    if url and (len(url) > 300 or not re.match(r"""^https?://[^\\s<>"']+$""", url)):
        raise ConfigurationError("地図の URL は http:// か https:// で始まる形にしてください")

    port = int(body.get("map_port", cfg.map_port))
    if not (1024 <= port <= 65535) or port == cfg.port:
        raise ConfigurationError("地図のポートは 1024〜65535 で、画面のポートと違う番号にしてください")

    restart = any(
        key in body and value_type(body[key]) != getattr(cfg, key)
        for key, value_type in (("host", str), ("map_on", bool), ("map_port", int))
    )
    server_restart = "map_url" in body and url != cfg.map_url

    for key, value_type in _ALLOWED_FIELDS.items():
        if key in body:
            setattr(cfg, key, value_type(body[key]) if key != "map_url" else url)

    cfg.workers = max(1, min(16, cfg.workers))
    cfg.save()
    return {"ok": True, "restart_needed": restart, "server_restart_needed": server_restart}
