from types import SimpleNamespace

import pytest

from regionmap.app.session import SessionError, SessionService


class TokenConfig:
    def __init__(self, valid="secret"):
        self.valid = valid
        self.tile_url = "tiles"
        self.workers = 3
        self.language = "ja"
        self.budget_bytes = 1000
        self.max_seconds = 60
        self.host = "0.0.0.0"
        self.port = 8765
        self.map_on = True
        self.map_port = 8766
        self.map_url = ""
        self.map_passphrase = "abc234"

    def check_token(self, token):
        return token == self.valid


def test_authentication_accepts_cookie_or_bearer():
    service = SessionService(TokenConfig())

    assert service.authenticate(
        cookie_token="secret", authorization="", method="GET", origin=None, host="example",
    )
    assert service.authenticate(
        cookie_token="wrong", authorization="Bearer secret", method="POST",
        origin="https://example", host="example",
    )


def test_bearer_header_takes_precedence_over_cookie():
    service = SessionService(TokenConfig())

    with pytest.raises(SessionError) as error:
        service.authenticate(
            cookie_token="secret", authorization="Bearer wrong", method="GET",
            origin=None, host="example",
        )

    assert error.value.status_code == 401


def test_authentication_rejects_invalid_token_and_cross_origin_write():
    service = SessionService(TokenConfig())

    with pytest.raises(SessionError) as error:
        service.authenticate(
            cookie_token=None, authorization="", method="GET", origin=None, host="example",
        )
    assert error.value.status_code == 401

    with pytest.raises(SessionError) as error:
        service.authenticate(
            cookie_token="secret", authorization="", method="PUT",
            origin="http://evil.example", host="example",
        )
    assert error.value.status_code == 403


def test_safe_methods_skip_origin_check_and_login_uses_token_validator():
    service = SessionService(TokenConfig())

    assert service.authenticate(
        cookie_token="secret", authorization="", method="OPTIONS",
        origin="http://evil.example", host="example",
    )
    assert service.accepts_login("secret")
    assert not service.accepts_login("wrong")


def test_dashboard_session_preserves_public_config_shape():
    service = SessionService(TokenConfig())

    assert service.dashboard_session() == {
        "ok": True,
        "config": {
            "tile_url": "tiles",
            "workers": 3,
            "language": "ja",
            "budget_bytes": 1000,
            "max_seconds": 60,
            "host": "0.0.0.0",
            "port": 8765,
            "map_on": True,
            "map_port": 8766,
            "map_url": "",
            "map_passphrase": "abc234",
        },
    }
