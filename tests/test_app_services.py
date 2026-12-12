from regionmap.app.app_services import AppServices, build_app_services
from regionmap.app.config import AppConfig
from regionmap.app.validation import safe_name


def test_build_app_services_without_server_integrations(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path))
    services = build_app_services(cfg)

    assert isinstance(services, AppServices)
    assert services.cfg is cfg
    assert services.bds is None
    assert services.worlds is None
    assert services.jobs is not None
    assert services.sessions is not None


def test_build_app_services_uses_world_job_hooks(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path))
    hooks = {"before": lambda *_: None}

    class Worlds:
        def job_hooks(self):
            return hooks

    services = build_app_services(cfg, worlds=Worlds())
    assert services.jobs.hooks is hooks


def test_safe_name_validation():
    assert safe_name("藤沢 市_1") == "藤沢 市_1"
    for value in ("", ".", "..", "a" * 49, "bad/name"):
        try:
            safe_name(value)
        except Exception as exc:
            assert getattr(exc, "status_code", None) == 400
        else:
            raise AssertionError(f"{value!r} should be rejected")
