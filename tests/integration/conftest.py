"""Shared fixtures for HTTP integration tests."""

import pytest
from fastapi.testclient import TestClient

from regionmap.app.config import AppConfig
from regionmap.app.server import create_app


@pytest.fixture
def client(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path), bds_dir=str(tmp_path / "bds"))
    token = cfg.new_token()
    app = create_app(cfg)
    test_client = TestClient(app)
    test_client.headers["Authorization"] = f"Bearer {token}"
    return test_client, token
