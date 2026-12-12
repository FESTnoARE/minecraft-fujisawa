import pytest

from regionmap.app.config import AppConfig
from regionmap.app.configuration import ConfigurationError, update_config


def test_update_config_applies_types_clamps_workers_and_persists(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path))
    result = update_config(cfg, {
        "workers": 99,
        "budget_bytes": "1234.5",
        "language": "en",
        "map_url": "https://example.test/map",
    })

    assert result == {"ok": True, "restart_needed": False, "server_restart_needed": True}
    assert cfg.workers == 16
    assert cfg.budget_bytes == 1234.5
    assert cfg.language == "en"
    assert AppConfig.load(tmp_path).map_url == "https://example.test/map"


def test_update_config_reports_restart_for_network_settings(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path))
    result = update_config(cfg, {"host": "127.0.0.1", "map_on": False})
    assert result["restart_needed"] is True
    assert result["server_restart_needed"] is False


@pytest.mark.parametrize("body", [
    {"map_url": "javascript:alert(1)"},
    {"map_url": "https://example.test/path with spaces"},
    {"map_url": "https://example.test/" + "a" * 300},
    {"map_port": 8765},
    {"map_port": 80},
])
def test_update_config_rejects_invalid_values(tmp_path, body):
    cfg = AppConfig(data_dir=str(tmp_path))
    with pytest.raises(ConfigurationError):
        update_config(cfg, body)
    assert not cfg.path.exists()


def test_update_config_clamps_workers_at_lower_bound(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path))
    update_config(cfg, {"workers": 0})
    assert cfg.workers == 1
