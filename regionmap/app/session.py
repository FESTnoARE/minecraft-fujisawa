"""Authentication and dashboard-session application service."""

import re


class SessionError(PermissionError):
    """Authentication or request-origin failure with an HTTP status."""

    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


class SessionService:
    """Centralize dashboard token checks and the authenticated session view."""

    def __init__(self, cfg):
        self.cfg = cfg

    def authenticate(self, *, cookie_token, authorization, method, origin, host):
        token = cookie_token
        header = authorization or ""
        if header.lower().startswith("bearer "):
            token = header[7:].strip()

        if not self.cfg.check_token(token):
            raise SessionError("認証が必要です", 401)

        if method not in ("GET", "HEAD", "OPTIONS"):
            if origin and re.sub(r"^https?://", "", origin) != host:
                raise SessionError("送信元が一致しません", 403)
        return True

    def accepts_login(self, token):
        return self.cfg.check_token(token)

    def dashboard_session(self):
        cfg = self.cfg
        return {
            "ok": True,
            "config": {
                "tile_url": cfg.tile_url,
                "workers": cfg.workers,
                "language": cfg.language,
                "budget_bytes": cfg.budget_bytes,
                "max_seconds": cfg.max_seconds,
                "host": cfg.host,
                "port": cfg.port,
                "map_on": cfg.map_on,
                "map_port": cfg.map_port,
                "map_url": cfg.map_url,
                "map_passphrase": cfg.map_passphrase,
            },
        }
