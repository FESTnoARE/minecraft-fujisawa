import os
import json
import shutil
import stat
import zipfile
from pathlib import Path

import pytest

from regionmap.app.config import AppConfig
from regionmap.bds.worlds import WorldError, WorldStore

TEMPLATE = Path(__file__).resolve().parent.parent / "regionmap" / "resources" / "empty_world"


class FakeBDS:
    def __init__(self, root):
        self.properties_path = root / "server.properties"
        self.properties_path.write_text("level-name=Main\nonline-mode=true\n")
        self.state = "stopped"
        self.players = {}
        self.sent = []
        self.on_spawn, self.on_started = [], []
        self.last_activity = 0.0
        self.held = set()
        self.other = None  # PID of a stray bedrock_server of this folder

    def active_world(self):
        for line in self.properties_path.read_text().splitlines():
            if line.startswith("level-name="):
                return line.split("=", 1)[1]

    def command(self, c):
        self.sent.append(c)

    def query(self, cmd, pattern, timeout=10):
        self.sent.append(cmd)
        return None

    def status(self):
        return {"version": "1.26.52.3"}

    def stop(self, *a, **k):
        self.state = "stopped"
        return "stopped"

    def start(self):
        self.state = "running"

    def other_instance_running(self):
        return self.other


@pytest.fixture
def store(tmp_path):
    if not TEMPLATE.exists():
        pytest.skip("empty world template missing")
    bds_dir = tmp_path / "bds"
    (bds_dir / "worlds").mkdir(parents=True)
    cfg = AppConfig(data_dir=str(tmp_path / "data"), bds_dir=str(bds_dir), autostart_server=False)
    bds = FakeBDS(bds_dir)
    ws = WorldStore(cfg, bds)
    shutil.copytree(TEMPLATE, bds_dir / "worlds" / "Main")
    shutil.copytree(TEMPLATE, bds_dir / "worlds" / "Other")
    yield ws, bds, tmp_path
    ws.shutdown()


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_export_import_roundtrip(store):
    ws, bds, tmp = store
    out = ws.export("Other", tmp / "o.mcworld")
    name = ws.import_file(out)
    assert name == "Other 2" or name.startswith("RegionMap")  # unique name from levelname.txt
    assert ws.exists(name)


def test_import_rejects_bad_archives(store):
    ws, bds, tmp = store
    with pytest.raises(WorldError):
        ws.import_file(_zip(tmp / "a.zip", {"../evil": "x", "level.dat": "x", "db/CURRENT": "x"}))
    with pytest.raises(WorldError):
        ws.import_file(_zip(tmp / "b.zip", {"readme.txt": "x"}))
    with pytest.raises(WorldError):
        ws.import_file(_zip(tmp / "c.zip", {"level.dat": "x"}))  # no db/
    bomb = tmp / "d.zip"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("level.dat", "x")
        z.writestr("db/CURRENT", b"\0" * 5_000_000)
    import regionmap.bds.worlds as W
    old = W.MAX_IMPORT_BYTES
    W.MAX_IMPORT_BYTES = 1_000_000  # total extracted size limit
    try:
        with pytest.raises(WorldError):
            ws.import_file(bomb)
    finally:
        W.MAX_IMPORT_BYTES = old
    link = tmp / "e.zip"
    with zipfile.ZipFile(link, "w") as z:
        info = zipfile.ZipInfo("db/CURRENT")
        info.external_attr = (0o120777 << 16)
        z.writestr(info, "/etc/passwd")
        z.writestr("level.dat", "x")
    with pytest.raises(WorldError):
        ws.import_file(link)
    with pytest.raises(WorldError):
        ws.path("../escape")


def test_import_nested_folder(store):
    ws, bds, tmp = store
    src = TEMPLATE
    zp = tmp / "nested.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in src.rglob("*"):
            if f.is_file():
                z.write(f, "MyWorld/" + f.relative_to(src).as_posix())
    name = ws.import_file(zp, "Nested")
    assert ws.exists(name)


def test_delete_rules(store):
    ws, bds, tmp = store
    with pytest.raises(WorldError):
        ws.delete("Main", "Main")  # active
    with pytest.raises(WorldError):
        ws.delete("Other", "wrong")
    r = ws.delete("Other", "Other", backup=True)
    assert r["backup"] and not ws.exists("Other")
    assert ws.list_backups("Other")


def test_permissions_applied_on_spawn(store):
    ws, bds, tmp = store
    g = ws.game("Main")
    g["players"] = {"Alice": "operator", "Bob": "member"}
    g["banned"] = ["Mallory"]
    ws.set_game("Main", g)
    for cb in bds.on_spawn:
        cb("Alice", "123")
        cb("Bob", "")
        cb("Mallory", "")
    assert 'op "Alice"' in bds.sent and 'deop "Bob"' in bds.sent
    assert any(c.startswith('kick "Mallory"') for c in bds.sent)
    props = bds.properties_path.read_text()
    assert "online-mode=false" in props and "allow-list=false" in props  # LAN workaround default
    assert json.loads((Path(ws.cfg.bds_dir) / "worlds" / "Main" / "regionmap.json").read_text())["xuids"]["Alice"] == "123"


def test_set_game_filters_unknown_keys(store):
    ws, bds, tmp = store
    g = ws.game("Main")
    g["properties"]["level-name"] = "../../etc"  # not allowed to be set this way
    g["properties"]["difficulty"] = "hard"
    g["gamerules"] = {"keepInventory": True, "evilRule": True}
    ws.set_game("Main", g)
    g2 = ws.game("Main")
    assert "level-name" not in g2["properties"] and g2["properties"]["difficulty"] == "hard"
    assert g2["gamerules"] == {"showCoordinates": True, "keepInventory": True}  # coordinates on by default
    assert "level-name=Main" in bds.properties_path.read_text()


def test_udp_ports_and_mapping(store):
    ws, bds, tmp = store
    g = ws.game("Main")
    g["udp_ports"] = "19150-19159"
    g["public_mapping"] = "203.0.113.5:19150-19159:19150-19159"
    ws.set_game("Main", g)
    assert "server-udp-ports=19150-19159,203.0.113.5:19150-19159:19150-19159" in bds.properties_path.read_text()
    g["public_mapping"] = "bad; rm -rf /"
    ws.set_game("Main", g)  # invalid -> property left unchanged
    assert "rm -rf" not in bds.properties_path.read_text()


def test_double_delete_does_not_break(store):
    """Two deletes of one world at once (a double click): one deletes, the other reports it gone -
    the second used to back up files the first was removing and crash with FileNotFoundError."""
    import threading
    ws, bds, tmp = store
    big = ws.path("Other") / "db"
    big.mkdir(exist_ok=True)
    for k in range(300):  # enough files that removing them takes a moment
        (big / f"{k:06d}.ldb").write_bytes(os.urandom(2048))
    out = []

    def go():
        try:
            out.append(ws.delete("Other", "Other", backup=True))
        except WorldError as ex:
            out.append(str(ex))
    th = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert sum(isinstance(r, dict) for r in out) == 1
    assert any(isinstance(r, str) and "ありません" in r for r in out)
    assert not ws.exists("Other") and "Other" not in [w["name"] for w in ws.list()]
    assert not list((ws.backups / "Other").glob("*.part"))
    assert not list(ws.root.glob(".deleting-*"))


def test_server_cannot_start_while_the_world_is_written(store, tmp_path):
    """Pressing start (or a crash restart) mid-write would lock the database and fail the swap on Windows."""
    from regionmap.bds.manager import EXE, BDSManager
    ws, bds, _ = store
    bds.state = "running"
    hooks = ws.job_hooks()
    hooks["before_commit"]("Main")
    assert bds.state == "stopped" and "Main" in bds.held
    real = BDSManager(AppConfig(data_dir=str(tmp_path / "d2"), bds_dir=str(bds.properties_path.parent)))
    (real.dir / EXE).write_bytes(b"")
    real.held = bds.held
    with pytest.raises(RuntimeError, match="書き込み中"):
        real.start()
    hooks["after_commit"]("Main")
    assert not bds.held and bds.state == "running"  # restarted because it was running before


def test_world_write_refuses_while_a_stray_server_runs(store):
    """A Bedrock server left by an app that did not exit keeps the world open: say so up front."""
    ws, bds, _ = store
    bds.other = 2044
    with pytest.raises(WorldError, match="2044"):
        ws.job_hooks()["before_commit"]("Main")
    assert not bds.held  # nothing stays held: the start button works again


def test_snapshot_releases_save_hold_when_save_query_fails(store, monkeypatch):
    ws, bds, _ = store
    bds.state = "running"
    calls = []

    def query(cmd, pattern, timeout=10):
        calls.append(cmd)
        if cmd == "save query":
            raise RuntimeError("simulated save query failure")
        return None

    monkeypatch.setattr(bds, "query", query)
    with pytest.raises(RuntimeError, match="simulated save query failure"):
        ws._snapshot_files("Main")
    assert calls[0] == "save hold"
    assert "save resume" in bds.sent


def test_snapshot_releases_save_hold_when_file_walk_fails(store, monkeypatch):
    import regionmap.bds.worlds as worlds_module

    ws, bds, _ = store
    bds.state = "running"
    monkeypatch.setattr(bds, "query", lambda *args, **kwargs: None)

    def broken_walk(_path):
        raise OSError("simulated disk error")

    monkeypatch.setattr(worlds_module.os, "walk", broken_walk)
    with pytest.raises(OSError, match="simulated disk error"):
        ws._snapshot_files("Main")
    assert "save resume" in bds.sent



def test_import_overwrite_is_failure_atomic(store, monkeypatch, tmp_path):
    ws, _, _ = store
    target = ws.path("Other")
    original = (target / "levelname.txt").read_bytes()
    archive = _zip(tmp_path / "replacement.zip", {
        "level.dat": b"new-level",
        "db/CURRENT": b"new-current",
    })
    real_replace = os.replace

    def fail_promotion(src, dst):
        if Path(src).name.startswith("rm_import_") and Path(dst) == target:
            raise OSError("simulated promotion failure")
        return real_replace(src, dst)

    monkeypatch.setattr("regionmap.bds.worlds.os.replace", fail_promotion)
    with pytest.raises(OSError, match="simulated promotion failure"):
        ws.import_file(archive, "Other", overwrite=True)
    assert target.exists()
    assert (target / "levelname.txt").read_bytes() == original
    assert (target / "level.dat").read_bytes() == (TEMPLATE / "level.dat").read_bytes()
    assert not list(ws.root.glob(".rollback-*"))
    assert not list(ws.root.glob("rm_import_*"))


def test_import_rejects_duplicate_and_special_entries(store, tmp_path):
    ws, _, _ = store
    duplicate = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(duplicate, "w") as z:
        z.writestr("level.dat", b"x")
        z.writestr("LEVEL.DAT", b"y")
        z.writestr("db/CURRENT", b"x")
    with pytest.raises(WorldError, match="重複"):
        ws.import_file(duplicate)

    special = tmp_path / "special.zip"
    with zipfile.ZipFile(special, "w") as z:
        info = zipfile.ZipInfo("level.dat")
        info.external_attr = (stat.S_IFIFO | 0o600) << 16
        z.writestr(info, b"x")
        z.writestr("db/CURRENT", b"x")
    with pytest.raises(WorldError, match="特殊ファイル"):
        ws.import_file(special)


def test_restore_preserves_existing_world_when_archive_is_invalid(store):
    ws, _, _ = store
    backup_dir = ws.backups / "Other"
    backup_dir.mkdir(parents=True)
    invalid = backup_dir / "broken.mcworld"
    invalid.write_bytes(b"not a zip")
    before = (ws.path("Other") / "levelname.txt").read_bytes()
    with pytest.raises(WorldError):
        ws.restore("Other", invalid.name)
    assert ws.path("Other").exists()
    assert (ws.path("Other") / "levelname.txt").read_bytes() == before


def test_import_slot_is_exclusive(store):
    ws, _, _ = store
    assert ws.import_slots.acquire(blocking=False)
    try:
        assert not ws.import_slots.acquire(blocking=False)
    finally:
        ws.import_slots.release()



def test_world_list_caches_recursive_size_and_mutations_invalidate(store, monkeypatch):
    import regionmap.bds.worlds as worlds_module

    ws, _, _ = store
    calls = []
    real_size = worlds_module._dir_size

    def counted(path):
        calls.append(Path(path).name)
        return real_size(path)

    monkeypatch.setattr(worlds_module, "_dir_size", counted)
    first = {item["name"]: item["bytes"] for item in ws.list()}
    assert set(first) == {"Main", "Other"}
    assert len(calls) == 2

    second = {item["name"]: item["bytes"] for item in ws.list()}
    assert second == first
    assert len(calls) == 2  # no second recursive walk within the TTL

    ws.copy("Other", "Clone")
    third = {item["name"]: item["bytes"] for item in ws.list()}
    assert "Clone" in third
    assert calls.count("Other") == 2  # source invalidated by copy
    assert calls.count("Clone") == 1  # destination measured once


def test_world_list_and_mutations_share_store_lock(store, monkeypatch):
    import threading
    import regionmap.bds.worlds as worlds_module

    ws, _, _ = store
    entered = threading.Event()
    release = threading.Event()
    copied = threading.Event()
    real_size = worlds_module._dir_size

    def blocked(path):
        entered.set()
        assert release.wait(timeout=2)
        return real_size(path)

    monkeypatch.setattr(worlds_module, "_dir_size", blocked)
    listing = threading.Thread(target=ws.list)
    listing.start()
    assert entered.wait(timeout=1)

    def copy_world():
        ws.copy("Other", "Concurrent")
        copied.set()

    copier = threading.Thread(target=copy_world)
    copier.start()
    assert not copied.wait(timeout=0.1)  # mutation waits for the consistent list snapshot
    release.set()
    listing.join(timeout=2)
    copier.join(timeout=2)
    assert not listing.is_alive() and not copier.is_alive()
    assert copied.is_set()
    assert ws.exists("Concurrent")
