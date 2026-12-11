"""The world's web map, the public map page and the map behaviour pack."""

import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from regionmap import mapview
from regionmap.app.config import AppConfig
from regionmap.app.publicmap import FAIL_PER_CLIENT, create_public_app
from regionmap.bds import mappack
from regionmap.region import Region

PLACES = [(0.0, 0.0, "藤沢町黄海", "quarter", 2), (900.0, 0.0, "藤沢町砂子田", "quarter", 2),
          (300.0, 300.0, "藤沢町", "town", 4)]


def _region():
    return Region((35.0, 139.0, 35.01, 139.012), scale=1.0)


def _web_tiles(tmp_path, reg, tiles):
    web = tmp_path / "web"
    web.mkdir()
    for tx, tz in tiles:
        y = np.zeros((256, 256), np.int32)
        b = np.full((256, 256), 1, np.int32)
        (web / mapview.tile_name(tx, tz)).write_bytes(mapview.render_tile(y, b))
    return web


def test_map_pyramid_and_partial_update(tmp_path):
    reg = _region()
    tiles = reg.tiles()
    web = _web_tiles(tmp_path, reg, tiles)
    world = tmp_path / "world"
    meta = mapview.build(world, web, reg, tiles, PLACES, spawn=(1, 2, 3), name="W")
    zm = mapview.zmax(reg)
    assert meta["zmax"] == zm and (reg.X1 - reg.X0) <= 256 * 2 ** zm
    assert len(list((world / mapview.MAP_DIR / "tiles" / str(zm)).rglob("*.webp"))) == len(tiles)
    top = mapview.tile_path(world, 0, 0, 0)
    assert top.is_file() and Image.open(top).size == (256, 256)
    assert mapview.load(world)["places"][0][2] == "藤沢町黄海"
    # a partial regeneration touches only its tiles and the tiles above them
    before = top.stat().st_mtime_ns
    one = [tiles[0]]
    time.sleep(0.01)
    mapview.build(world, web, reg, one, PLACES)
    assert top.stat().st_mtime_ns != before
    assert len(list((world / mapview.MAP_DIR / "tiles" / str(zm)).rglob("*.webp"))) == len(tiles)


def test_area_name():
    assert mapview.area_name(PLACES, 850, 20) == "藤沢町 藤沢町砂子田"
    assert mapview.area_name(PLACES, 5000, 5000) == "藤沢町"  # no small place within 1.5 km
    assert mapview.area_name([], 0, 0) == ""


class FakeBDS:
    def __init__(self):
        self.positions = {}

    def active_world(self):
        return "W"


class FakeWorlds:
    def __init__(self, root):
        self.root = root

    def exists(self, name):
        return (self.root / name).exists()

    def path(self, name):
        return self.root / name


@pytest.fixture
def public(tmp_path):
    reg = _region()
    tiles = reg.tiles()
    mapview.build(tmp_path / "worlds" / "W", _web_tiles(tmp_path, reg, tiles), reg, tiles, PLACES, name="W")
    cfg = AppConfig(data_dir=str(tmp_path / "data"))
    cfg.new_token()
    cfg.new_map_passphrase()
    bds = FakeBDS()
    app = create_public_app(cfg, bds, FakeWorlds(tmp_path / "worlds"))
    return TestClient(app), cfg, bds


def test_public_map_needs_the_passphrase(public):
    c, cfg, bds = public
    assert c.get("/").status_code == 200 and "合言葉" in c.get("/").text
    assert c.get("/leaflet.js").status_code == 200
    for path in ("/api/map", "/api/players", "/tiles/0/0/0.webp"):
        assert c.get(path).status_code == 401
    assert c.get("/index.html").status_code == 404  # the dashboard is not on this port
    assert c.get("/api/session").status_code in (401, 404)
    assert c.post("/api/login", json={"passphrase": "nope"}).status_code == 401
    assert c.post("/api/login", json={"passphrase": cfg.map_passphrase.upper()}).status_code == 200
    m = c.get("/api/map").json()
    assert m["name"] == "W" and len(m["places"]) == 3
    assert c.get("/tiles/0/0/0.webp").headers["content-type"] == "image/webp"
    bds.positions = {"ABOGADO": {"x": 1.0, "y": 60.0, "z": 2.0, "d": "overworld", "r": 90.0, "t": time.time()},
                     "gone": {"x": 0, "y": 0, "z": 0, "d": "overworld", "r": 0, "t": time.time() - 60}}
    assert [p["name"] for p in c.get("/api/players").json()["players"]] == ["ABOGADO"]
    cfg.new_map_passphrase()  # a new passphrase ends the sessions
    assert c.get("/api/map").status_code == 401


def test_public_map_stops_guessing(public):
    c, cfg, _ = public
    for _ in range(FAIL_PER_CLIENT):
        assert c.post("/api/login", json={"passphrase": "wrong1"}).status_code == 401
    assert c.post("/api/login", json={"passphrase": cfg.map_passphrase}).status_code == 429


def test_positions_from_the_script_are_kept_not_logged(tmp_path):
    from regionmap.bds.manager import BDSManager
    m = BDSManager(AppConfig(data_dir=str(tmp_path), bds_dir=str(tmp_path / "bds")))
    m._add_line('[2026-11-01 12:14:28:177 INFO] [Scripting] RMPOS [{"n":"ABOGADO","x":527.5,"y":52,"z":-3733.5,'
                '"d":"minecraft:overworld","r":-90}]')
    assert m.positions["ABOGADO"]["x"] == 527.5 and m.positions["ABOGADO"]["d"] == "overworld"
    assert not m.lines  # not in the server log
    m._add_line("[2026-11-01 12:14:30:181 INFO] [Scripting] RMPOS []")
    assert m.positions == {}


def test_map_pack_files(tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    (w / "world_behavior_packs.json").write_text(json.dumps([{"pack_id": "other", "version": [1, 0, 0]}]))
    v = mappack.write(w, PLACES, {"url": "http://x:8766/", "passphrase": "abc234"})
    man = json.loads((w / "behavior_packs" / mappack.PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert man["header"]["version"] == v and man["dependencies"][0]["module_name"] == "@minecraft/server"
    js = (w / "behavior_packs" / mappack.PACK_DIR / "scripts" / "main.js").read_text(encoding="utf-8")
    assert "藤沢町砂子田" in js and "abc234" in js and "RMPOS" in js
    reg = json.loads((w / "world_behavior_packs.json").read_text())
    assert [p["pack_id"] for p in reg] == ["other", mappack.PACK_UUID]
    mappack.write(w, PLACES, None)  # written again: still one entry, no map address
    reg = json.loads((w / "world_behavior_packs.json").read_text())
    assert len(reg) == 2
    assert "const MAP = null" in (w / "behavior_packs" / mappack.PACK_DIR / "scripts" / "main.js").read_text(encoding="utf-8")


def test_map_wall(tmp_path):
    from regionmap.bds import mapwall
    from regionmap.bedrock import leveldb, nbt
    from regionmap.writer import Stager, commit
    reg = _region()
    tiles = reg.tiles()
    w = tmp_path / "w"
    st = Stager(tmp_path / "s")
    st.stage(0, 0, np.zeros((16, 384, 16), np.uint16))
    commit(w, st, spawn=(8, -60, 8))
    mapview.build(w, _web_tiles(tmp_path, reg, tiles), reg, tiles, PLACES, spawn=(8, -60, 8), name="W")
    info = {"url": "http://x:8766/", "passphrase": "abc234"}
    ver, spawn = mapwall.prepare(w, info)
    maps = leveldb.read_db(w / "db", want=lambda k: k.startswith(b"map_"))
    assert sorted(maps) == sorted(f"map_{i}".encode() for i in mapwall.map_ids(ver))
    _, m, _ = nbt.loads(maps[f"map_{mapwall.map_ids(ver)[0]}".encode()])
    assert len(m["colors"]) == 128 * 128 * 4 and m["mapLocked"].v == 1
    _, s, _ = nbt.loads((w / "behavior_packs" / mappack.PACK_DIR / "structures" / "regionmap" / "wall.mcstructure").read_bytes())
    assert [v.v for v in s["size"]] == [4, 4, 2]
    frames = s["structure"]["palette"]["default"]["block_position_data"]
    assert len(frames) == 16
    uuids = {f["block_entity_data"]["Item"]["tag"]["map_uuid"].v for f in frames.values()}
    assert uuids == set(mapwall.map_ids(ver))
    assert mapwall.prepare(w, info, done_version=ver) == (ver, spawn)  # unchanged: nothing written again
    assert len(leveldb.read_db(w / "db", want=lambda k: k.startswith(b"map_"))) == 16
    assert mapwall.prepare(w, {**info, "passphrase": "zzz999"}, done_version=ver)[0] != ver  # new passphrase: new picture
    assert mapwall.place_command(spawn) == "structure load regionmap:wall 6 -62 2"
