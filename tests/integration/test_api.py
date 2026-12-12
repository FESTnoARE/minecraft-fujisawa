import pytest
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

pytestmark = pytest.mark.integration
from fastapi.testclient import TestClient

from regionmap.app.config import AppConfig
from regionmap.app.server import create_app


@pytest.fixture
def client(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path), bds_dir=str(tmp_path / "bds"))
    tok = cfg.new_token()
    app = create_app(cfg)
    c = TestClient(app)
    c.headers["Authorization"] = f"Bearer {tok}"
    return c, tok


def test_auth_required(client):
    c, tok = client
    anon = TestClient(c.app)
    assert anon.get("/api/health").status_code == 200
    assert anon.get("/api/jobs").status_code == 401
    assert anon.post("/api/login", json={"token": "nope"}).status_code == 401
    r = anon.post("/api/login", json={"token": tok})
    assert r.status_code == 200 and "rm_token" in r.cookies
    assert anon.get("/api/jobs").status_code == 200  # cookie works


def test_origin_check(client):
    c, _ = client
    r = c.put("/api/config", json={"workers": 2}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    r = c.put("/api/config", json={"workers": 2}, headers={"Origin": "http://testserver"})
    assert r.status_code == 200


def test_name_validation(client):
    c, _ = client
    assert c.get("/api/projects/..%2F..%2Fetc").status_code in (400, 404)
    assert c.delete("/api/projects/a%2Fb").status_code in (400, 404, 405)  # never reaches a handler


def test_meta_and_jobs_list(client):
    c, _ = client
    m = c.get("/api/meta").json()
    assert "satoyama" in m["presets"] and "temperate_jp" in m["climates"]
    assert c.get("/api/jobs").json() == []
    assert c.post("/api/jobs/nope/cancel").status_code == 404


def test_job_delete_only_registered(client, tmp_path):
    c, _ = client
    victim = tmp_path / "keep.txt"
    victim.write_text("x")
    assert c.delete("/api/jobs/..").status_code in (404, 405)
    assert c.delete("/api/jobs/nonexistent").status_code == 404
    assert victim.exists()


def test_grid_landmark_map_returns_layout(client):
    c, _ = client
    lms = [{"name": "a", "bbox": [38.858, 141.343, 38.870, 141.360]},
           {"name": "b", "bbox": [38.920, 141.120, 38.930, 141.135]}]
    r = c.post("/api/grid", json={"region": {"mode": "landmarks", "landmarks": lms, "gap_m": 300, "scale": 2}})
    assert r.status_code == 200
    lay = r.json()["layout"]
    assert [x["name"] for x in lay["rects"]] == ["a", "b"] and lay["links"] == [[0, 1]]
    assert r.json()["lines"] == []
    bad = c.post("/api/grid", json={"region": {"mode": "landmarks", "landmarks": [], "scale": 2}})
    assert bad.status_code == 400


def test_object_mode_is_gone(client):
    """Maps are made from OSM (and the elevation data): the Mapillary object mode was removed."""
    c, _ = client
    obj = {"mode": "object", "object": {"lat": 35.0, "lon": 139.0, "size_m": 20}}
    r = c.post("/api/estimate", json={"region": obj})
    assert r.status_code == 400 and "オブジェクト" in r.json()["error"]
    assert c.post("/api/jobs/x/addon", json={"block_cm": 5}).status_code in (404, 405)
    assert c.put("/api/mapillary_token", json={"token": "MLY|x"}).status_code in (404, 405)
    assert "mapillary" not in c.get("/api/session").json()["config"]


def test_shutdown_api(client, monkeypatch):
    """stop.cmd: token required, refused while generating unless forced."""
    c, _ = client
    assert TestClient(c.app).post("/api/shutdown").status_code == 401
    assert c.post("/api/shutdown").status_code == 503  # not started by __main__
    calls = []
    c.app.state.shutdown = lambda: calls.append(1)
    jobs = c.app.state.jobs
    monkeypatch.setattr(jobs, "active", lambda: object())
    assert c.post("/api/shutdown").status_code == 409 and not calls
    assert c.post("/api/shutdown?force=true").status_code == 200 and calls == [1]
    monkeypatch.setattr(jobs, "active", lambda: None)
    assert c.post("/api/shutdown").status_code == 200 and calls == [1, 1]



def test_invalid_login_delay_does_not_block_health_endpoint(client):
    c, _ = client
    anon = TestClient(c.app)
    started = Event()

    def invalid_login():
        started.set()
        return anon.post("/api/login", json={"token": "invalid-token"})

    with ThreadPoolExecutor(max_workers=1) as pool:
        login = pool.submit(invalid_login)
        assert started.wait(timeout=1)
        time.sleep(0.05)  # allow the login request to enter its delay
        before = time.monotonic()
        health = anon.get("/api/health")
        elapsed = time.monotonic() - before
        assert health.status_code == 200
        assert elapsed < 0.3
        assert login.result(timeout=2).status_code == 401
