import threading
import time

from regionmap.app.config import AppConfig
from regionmap.bds import manager as manager_module
from regionmap.bds.manager import BDSManager


def make_manager(tmp_path):
    bds_dir = tmp_path / "bds"
    bds_dir.mkdir()
    cfg = AppConfig(data_dir=str(tmp_path / "data"), bds_dir=str(bds_dir), autostart_server=False)
    return BDSManager(cfg)


def test_log_retention_removes_expired_files_but_keeps_today(tmp_path, monkeypatch):
    monkeypatch.setattr(manager_module, "LOG_RETENTION_DAYS", 7)
    monkeypatch.setattr(manager_module, "LOG_MAX_BYTES", 1024)
    manager = make_manager(tmp_path)
    old = manager.log_dir / "bds-20200101.log"
    recent = manager.log_dir / "bds-20261211.log"
    today = manager.log_dir / time.strftime("bds-%Y%m%d.log")
    old.write_text("old")
    recent.write_text("recent")
    today.write_text("active")
    now = time.time()
    import os
    os.utime(old, (now - 30 * 86400, now - 30 * 86400))
    os.utime(recent, (now - 86400, now - 86400))
    manager._prune_logs(now)
    assert not old.exists()
    assert recent.exists()
    assert today.exists()


def test_log_retention_enforces_total_budget_oldest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(manager_module, "LOG_RETENTION_DAYS", 36500)
    monkeypatch.setattr(manager_module, "LOG_MAX_BYTES", 6)
    manager = make_manager(tmp_path)
    import os
    now = time.time()
    older = manager.log_dir / "bds-20261201.log"
    newer = manager.log_dir / "bds-20261202.log"
    older.write_bytes(b"1234")
    newer.write_bytes(b"5678")
    os.utime(older, (now - 20, now - 20))
    os.utime(newer, (now - 10, now - 10))
    manager._prune_logs(now)
    assert not older.exists()
    assert newer.exists()


def test_parse_updates_player_state_atomically_and_callbacks_run_unlocked(tmp_path):
    manager = make_manager(tmp_path)
    called = threading.Event()
    callback_lock_state = []

    def on_spawn(name, xuid):
        acquired = manager.lock.acquire(blocking=False)
        callback_lock_state.append(acquired)
        if acquired:
            manager.lock.release()
        called.set()

    manager.on_spawn.append(on_spawn)
    manager._parse("Player connected: Alice, xuid: 123")
    manager._parse("Player Spawned: Alice xuid: 123")
    assert called.wait(2)
    assert callback_lock_state == [True]
    snapshot = manager.status()
    assert snapshot["players"] == ["Alice"]
    assert manager.players["Alice"]["xuid"] == "123"


def test_position_snapshot_is_replaced_under_manager_lock(tmp_path):
    manager = make_manager(tmp_path)
    payload = '[{"n":"Alice","x":1,"y":2,"z":3,"d":"minecraft:overworld"}]'
    manager._positions(payload)
    with manager.lock:
        pos = manager.positions["Alice"]
        assert (pos["x"], pos["y"], pos["z"], pos["d"], pos["r"]) == (
            1.0, 2.0, 3.0, "overworld", 0.0
        )


def test_concurrent_player_updates_and_status_snapshots_are_consistent(tmp_path):
    manager = make_manager(tmp_path)
    errors = []

    def writer(index):
        try:
            name = f"Player{index}"
            manager._parse(f"Player connected: {name}, xuid: {index}")
            manager._parse(f"Player Spawned: {name} xuid: {index}")
        except Exception as ex:
            errors.append(ex)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(40)]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        snapshot = manager.status()
        assert snapshot["players"] == sorted(snapshot["players"])
    for thread in threads:
        thread.join()
    assert not errors
    assert len(manager.status()["players"]) == 40
