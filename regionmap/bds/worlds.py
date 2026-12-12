"""World folders of the BDS: list, activate, export/import (.mcworld), copy, rename, delete,
backups, per-world game settings (regionmap.json) and name-based permissions."""

import json
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import zipfile
import uuid
from pathlib import Path

from .. import params as P
from ..project import DEFAULT_GAME
from .. import mapview
from ..mapview import MAP_DIR
from . import mappack, mapwall
from .manager import write_properties

META = "regionmap.json"
THUMB = "regionmap_preview.png"
WORLD_SIZE_CACHE_TTL_SECONDS = 30
MAX_IMPORT_BYTES = 20 * 1024**3
MAX_IMPORT_FILES = 200000
PROPERTY_KEYS = {"server-name", "gamemode", "force-gamemode", "difficulty", "allow-cheats", "max-players",
                 "view-distance", "tick-distance", "player-idle-timeout", "default-player-permission-level",
                 "level-seed", "chat-restriction", "disable-player-interaction", "texturepack-required"}
GAMERULES = {"doDaylightCycle", "doWeatherCycle", "keepInventory", "doMobSpawning", "doFireTick", "tntExplodes",
             "pvp", "showCoordinates", "doImmediateRespawn", "randomTickSpeed", "mobGriefing", "naturalRegeneration",
             "doInsomnia", "showDaysPlayed", "playersSleepingPercentage", "fallDamage", "drowningDamage"}


class WorldError(Exception):
    pass


def lan_address():
    """This PC's address on the LAN (the interface of the default route; nothing is sent)."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
    except OSError:
        return "localhost"


def _dir_size(p):
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


TRASH = ".deleting-"  # a world being deleted is renamed to this prefix first


class WorldStore:
    def __init__(self, cfg, bds):
        self.cfg = cfg
        self.bds = bds
        self.root = Path(cfg.bds_dir) / "worlds"
        self.root.mkdir(parents=True, exist_ok=True)
        self.backups = cfg.data / "backups"
        self.lock = threading.RLock()
        self._size_cache = {}
        # Recover interrupted replacement transactions before serving world operations.
        for old in self.root.glob(".rollback-*"):
            target_name, _, _ = old.name[len(".rollback-"):].rpartition("-")
            target = self.root / target_name
            if target_name and not target.exists():
                try:
                    os.replace(old, target)
                except OSError:
                    continue
            else:
                shutil.rmtree(old, ignore_errors=True)
        for old in self.root.glob(TRASH + "*"):  # deletes cut short by a restart
            shutil.rmtree(old, ignore_errors=True)
        self.import_slots = threading.BoundedSemaphore(1)
        bds.on_spawn.append(self._on_spawn)
        bds.on_started.append(self._on_started)
        if hasattr(bds, "on_before_start"):
            bds.on_before_start.append(self.write_map_pack)
        self._stop = threading.Event()
        threading.Thread(target=self._backup_loop, daemon=True).start()

    def shutdown(self):
        self._stop.set()

    # ---------------------------------------------------------------- helpers
    def path(self, name):
        p = (self.root / name).resolve()
        if p.parent != self.root.resolve():
            raise WorldError("不正な名前です")
        return p

    def exists(self, name):
        return (self.path(name) / "level.dat").exists()

    def meta(self, name):
        f = self.path(name) / META
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return {}

    def save_meta(self, name, meta):
        f = self.path(name) / META
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(f)

    def game(self, name):
        return P.merge(DEFAULT_GAME, self.meta(name).get("game") or {})

    def _invalidate_size(self, *names):
        for name in names:
            if name:
                self._size_cache.pop(name, None)

    def _world_size(self, path):
        now = time.monotonic()
        cached = self._size_cache.get(path.name)
        if cached and now - cached[0] < WORLD_SIZE_CACHE_TTL_SECONDS:
            return cached[1]
        size = _dir_size(path)
        self._size_cache[path.name] = (now, size)
        return size

    def list(self):
        # A single store lock gives listing a consistent view while mutations run.
        # Size values are cached separately, so normal refreshes do not recursively
        # walk every LevelDB file again.
        with self.lock:
            active = self.bds.active_world()
            out = []
            for p in sorted(self.root.iterdir()):
                if p.name.startswith(".") or not (p / "level.dat").exists():
                    continue
                try:
                    modified = (p / "level.dat").stat().st_mtime
                except OSError:
                    continue
                m = self.meta(p.name)
                out.append({"name": p.name, "active": p.name == active, "bytes": self._world_size(p),
                            "modified": modified, "bbox": (m.get("project") or {}).get("region", {}).get("bbox"),
                            "generated": m.get("generated"), "thumbnail": (p / THUMB).exists()})
            return out

    # ---------------------------------------------------------------- game settings
    def set_game(self, name, game):
        with self.lock:
            m = self.meta(name)
            g = P.merge(DEFAULT_GAME, game)
            g["properties"] = {k: str(v) for k, v in g["properties"].items() if k in PROPERTY_KEYS}
            g["gamerules"] = {k: v for k, v in g["gamerules"].items() if k in GAMERULES}
            g["players"] = {str(k)[:32]: v for k, v in g["players"].items()
                            if v in ("visitor", "member", "operator")}
            g["banned"] = [str(b)[:32] for b in g["banned"]][:500]
            m["game"] = g
            self.save_meta(name, m)
            restart = False
            if name == self.bds.active_world():
                self.apply_properties(name)
                restart = True  # properties are read at start
                if self.bds.state == "running":
                    self.apply_runtime(name)
            return {"ok": True, "restart_needed": restart}

    def apply_properties(self, name):
        g = self.game(name)
        props = dict(g["properties"])
        props["default-player-permission-level"] = g.get("default_permission", "member")
        props["level-name"] = name
        ports = str(g.get("udp_ports") or "19140-19149").strip()
        mapping = str(g.get("public_mapping") or "").strip()
        port_re = r"^(\[?[0-9a-fA-F:.]+\]?:)?\d{2,5}(-\d{2,5})?(:\d{2,5}(-\d{2,5})?)?$"
        entries = [e for e in [ports, mapping] if e]
        if all(re.match(port_re, e) for e in entries):
            props["server-udp-ports"] = ",".join(entries)
        if g.get("lan_workaround", True):
            props["online-mode"], props["allow-list"] = "false", "false"
        else:
            props["online-mode"], props["allow-list"] = "true", "true" if g.get("allowlist") else "false"
            self._write_permissions_json(name)
        write_properties(self.bds.properties_path, props)

    def _write_permissions_json(self, name):
        """online-mode=true: permissions.json needs XUIDs - use those seen in the logs."""
        g = self.game(name)
        seen = self.meta(name).get("xuids", {})
        perms = [{"permission": role, "xuid": seen[n]} for n, role in g["players"].items() if seen.get(n)]
        (Path(self.cfg.bds_dir) / "permissions.json").write_text(json.dumps(perms, indent=1), encoding="utf-8")

    def apply_runtime(self, name):
        g = self.game(name)
        for k, v in g["gamerules"].items():
            v = str(v).lower() if isinstance(v, bool) else str(v)
            self.bds.command(f"gamerule {k} {v}")
        for player in list(self.bds.players):
            self._on_spawn(player, "")

    def map_info(self):
        """Address and passphrase of the public map that the game shows, or None when it is off."""
        if not getattr(self.cfg, "map_on", False) or not getattr(self.cfg, "map_passphrase", ""):
            return None
        return {"url": self.cfg.map_url or f"http://{lan_address()}:{self.cfg.map_port}/",
                "passphrase": self.cfg.map_passphrase}

    def write_map_pack(self, name=None):
        """The map behaviour pack of a world (default: the active one): area names, map address."""
        name = name or self.bds.active_world()
        if not name or not self.exists(name):
            return None
        meta = mapview.load(self.path(name)) or {}
        # the script reports the players' positions through BDS's content log (console.log)
        write_properties(self.bds.properties_path, {"content-log-console-output-enabled": "true"})
        version = mappack.write(self.path(name), meta.get("places") or [], self.map_info())
        try:  # the map wall: maps into the database now (BDS is not running), placed once it runs
            m = self.meta(name)
            wall = m.get("map_wall") or {}
            got = mapwall.prepare(self.path(name), self.map_info(), wall.get("version"))
            if got and got[0] != wall.get("version"):
                m["map_wall"] = {"version": got[0], "spawn": list(got[1]), "placed": False}
                self.save_meta(name, m)
        except Exception as ex:  # the world works without the wall
            print(f"map wall skipped: {type(ex).__name__}: {ex}", flush=True)
        return version

    def place_map_wall(self, name):
        """Once BDS runs: put the wall (frames with the maps) up if it is not there yet."""
        m = self.meta(name)
        wall = m.get("map_wall") or {}
        if not wall or wall.get("placed"):
            return
        x, y, z = mapwall.origin(wall["spawn"])
        # load the area first, so the wall is placed now (else BDS queues it until a player comes)
        self.bds.command(f"tickingarea add circle {x} {y} {z} 1 regionmap_wall true")
        time.sleep(8)
        line = self.bds.query(mapwall.place_command(wall["spawn"]), r"(?i)structure|placement|構造", timeout=10)
        self.bds.command("tickingarea remove regionmap_wall")
        ok = bool(line) and bool(re.search(r"(?i)loaded a structure|placement request has been queued", line))
        print(f"map wall: {line}", flush=True)
        if ok:
            m["map_wall"]["placed"] = True
            self.save_meta(name, m)

    def _on_started(self):
        name = self.bds.active_world()
        if name and self.exists(name):
            time.sleep(1)
            self.apply_runtime(name)
            try:
                self.place_map_wall(name)
            except Exception as ex:
                print(f"map wall not placed: {type(ex).__name__}: {ex}", flush=True)

    def _on_spawn(self, player, xuid):
        name = self.bds.active_world()
        if not name:
            return
        g = self.game(name)
        if xuid:
            m = self.meta(name)
            m.setdefault("xuids", {})[player] = xuid
            self.save_meta(name, m)
        if player in g["banned"]:
            self.bds.command(f'kick "{player}" このサーバーには参加できません')
            return
        role = g["players"].get(player)
        if role == "operator":
            self.bds.command(f'op "{player}"')
        elif role in ("member", "visitor"):
            self.bds.command(f'deop "{player}"')

    # ---------------------------------------------------------------- activate
    def activate(self, name):
        with self.lock:
            if not self.exists(name):
                raise WorldError("ワールドがありません")
            was_running = self.bds.state in ("running", "starting")
            if was_running and self.bds.stop() != "stopped":
                raise WorldError("サーバーが止まりませんでした")
            self.apply_properties(name)
            if was_running or self.cfg.autostart_server:
                self.bds.start()
            self._invalidate_size(name)
            return {"ok": True}

    # ---------------------------------------------------------------- export / backup

    def _snapshot_files(self, name):
        """Return snapshot files and guarantee save resume after every acquired hold."""
        p = self.path(name)
        active_running = name == self.bds.active_world() and self.bds.state == "running"
        held = False
        try:
            lengths = None
            if active_running:
                # Do not query the file list until save hold has completed.
                held = True  # query may time out after the command has already reached BDS
                self.bds.query("save hold", r"Data saved|Saving|already", timeout=30)
                time.sleep(0.5)
                line = None
                for _ in range(30):
                    line = self.bds.query(
                        "save query", r"\S+/(db/\S+|level\.dat):\d+", timeout=2
                    )
                    if line:
                        break
                lengths = {}
                if line:
                    for item in line.split(","):
                        item = item.strip()
                        if ":" not in item:
                            continue
                        path, ln = item.rsplit(":", 1)
                        rel = path.split("/", 1)[1] if "/" in path else path
                        try:
                            lengths[rel] = int(ln)
                        except ValueError:
                            pass

            files = []
            for root, _, fs in os.walk(p):
                for filename in fs:
                    ap = Path(root) / filename
                    rel = ap.relative_to(p).as_posix()
                    if rel.startswith(MAP_DIR + "/"):
                        continue
                    files.append((rel, ap, lengths.get(rel) if lengths else None))
            return files, held
        except BaseException:
            if held:
                try:
                    self.bds.command("save resume")
                except Exception as resume_error:
                    print(f"save resume failed after snapshot error: {resume_error}", flush=True)
            raise


    def export(self, name, dest=None):
        """Write <name>.mcworld; returns its path. Works while the server is running."""
        if not self.exists(name):
            raise WorldError("ワールドがありません")
        with self.lock:
            files, held = self._snapshot_files(name)
            tmp = None
            try:
                out = Path(dest) if dest else Path(tempfile.mkdtemp(prefix="rm_export_")) / f"{name}.mcworld"
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".part")
                with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                    for rel, ap, ln in files:
                        if rel.endswith((".tmp", ".part")):
                            continue
                        with open(ap, "rb") as fh:
                            data = fh.read() if ln is None else fh.read(ln)
                        z.writestr(rel, data)
                tmp.replace(out)
                return out
            except FileNotFoundError:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
                raise WorldError("書き出し中にワールドのファイルが消えました(削除や生成と重なりました)")
            except BaseException:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
                raise
            finally:
                if held:
                    try:
                        self.bds.command("save resume")
                    except Exception as resume_error:
                        print(f"save resume failed after export: {resume_error}", flush=True)

    def backup(self, name, reason="manual"):
        with self.lock:
            d = self.backups / name
            d.mkdir(parents=True, exist_ok=True)
            out = self.export(name, d / f"{time.strftime('%Y%m%d-%H%M%S')}-{reason}.mcworld")
            for part in d.glob("*.part"):  # left by an export that crashed
                part.unlink(missing_ok=True)
            files = sorted(d.glob("*.mcworld"))
            for old in files[:-max(1, self.cfg.backup_keep)]:
                old.unlink()
            return out

    def list_backups(self, name=None):
        out = []
        for d in sorted(self.backups.glob("*")) if self.backups.exists() else []:
            if name and d.name != name:
                continue
            for f in sorted(d.glob("*.mcworld"), reverse=True):
                out.append({"world": d.name, "file": f.name, "bytes": f.stat().st_size, "time": f.stat().st_mtime})
        return out

    def restore(self, world, file, as_name=None):
        with self.lock:
            src = self.backups / world / file
            if not src.exists() or src.parent.resolve() != (self.backups / world).resolve():
                raise WorldError("バックアップがありません")
            target = as_name or world
            if target == self.bds.active_world() and self.bds.state in ("running", "starting"):
                raise WorldError("サーバーで使用中のワールドには上書きで戻せません。別名で戻すか、先に切り替えてください")
            if self.exists(target):
                # Preserve the pre-restore snapshot, but let import_file perform an atomic
                # staged replacement so a failed promotion never destroys the current world.
                self.backup(target, "before-restore")
            return self.import_file(src, target, overwrite=True)

    def _backup_loop(self):
        while not self._stop.wait(300):
            hours = self.cfg.backup_interval_h
            name = self.bds.active_world()
            if not hours or not name or self.bds.state != "running" or not self.exists(name):
                continue
            last = max((b["time"] for b in self.list_backups(name)), default=0)
            # only if someone played since the last backup (an idle world doesn't change)
            if last and self.bds.last_activity < last:
                continue
            if time.time() - last >= hours * 3600:
                try:
                    self.backup(name, "auto")
                except Exception as ex:
                    print("auto backup failed:", ex, flush=True)

    # ---------------------------------------------------------------- import
    def unique_name(self, base):
        base = re.sub(r"[^A-Za-z0-9぀-ヿ一-鿿_\- ]", "_", base).strip() or "World"
        base = base[:40]
        name, i = base, 2
        while (self.root / name).exists():
            name = f"{base} {i}"
            i += 1
        return name

    def import_file(self, zpath, name=None, overwrite=False):
        """Serialize world import with other mutations; preserve the public API."""
        with self.lock:
            result = self._import_file_locked(zpath, name, overwrite)
            self._invalidate_size(result)
            return result

    def _import_file_locked(self, zpath, name=None, overwrite=False):
        """Validate, stage, and atomically promote a .mcworld / zip."""
        zpath = Path(zpath)
        try:
            z = zipfile.ZipFile(zpath)
        except (zipfile.BadZipFile, OSError):
            raise WorldError("zip / .mcworld ではありません")
        with z:
            infos = z.infolist()
            if len(infos) > MAX_IMPORT_FILES:
                raise WorldError("ファイル数が多すぎます")
            total = sum(i.file_size for i in infos)
            if total > MAX_IMPORT_BYTES:
                raise WorldError("展開後の大きさが上限を超えます")
            if total > shutil.disk_usage(self.root).free * 0.8:
                raise WorldError("ディスクの空きが足りません")
            names = []
            seen = set()
            for i in infos:
                n = i.filename.replace("\\", "/")
                normalized = n.rstrip("/")
                if (not n or n.startswith("/") or re.match(r"^[A-Za-z]:", n)
                        or any(part in ("", ".", "..") for part in n.rstrip("/").split("/"))):
                    raise WorldError(f"不正なパスが含まれています: {i.filename}")
                key = normalized.casefold()
                if key in seen:
                    raise WorldError(f"重複したファイル名が含まれています: {i.filename}")
                seen.add(key)
                if i.flag_bits & 0x1:
                    raise WorldError("暗号化された zip は取り込めません")
                mode = (i.external_attr >> 16) & 0o170000
                if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise WorldError("特殊ファイルは取り込めません")
                if i.file_size > 1024 * 1024 and i.file_size > max(i.compress_size, 1) * 1000:
                    raise WorldError("圧縮率が高すぎるファイルが含まれています")
                names.append(n)
            # level.dat at the root, or inside a single top folder
            prefix = ""
            if "level.dat" not in names:
                tops = {n.split("/", 1)[0] for n in names if "/" in n}
                cand = [t for t in tops if f"{t}/level.dat" in names]
                if len(cand) != 1:
                    raise WorldError("level.dat が見つかりません(統合版のワールドではありません)")
                prefix = cand[0] + "/"
            if not any(n.startswith(prefix + "db/") for n in names):
                raise WorldError("db フォルダが見つかりません")
            if name is None:
                inner = z.read(prefix + "levelname.txt").decode("utf-8", "replace").strip() \
                    if prefix + "levelname.txt" in names else zpath.stem
                name = self.unique_name(inner)
            target = self.path(name)
            if target.exists() and not overwrite:
                raise WorldError("同じ名前のワールドがあります")
            if target.exists() and name == self.bds.active_world() and self.bds.state in ("running", "starting"):
                raise WorldError("サーバーで使用中のワールドには上書きできません")
            tmpdir = Path(tempfile.mkdtemp(prefix="rm_import_", dir=self.root))
            rollback = None
            try:
                written = 0
                for i, n in zip(infos, names):
                    if not n.startswith(prefix) or n.endswith("/"):
                        continue
                    rel = n[len(prefix):]
                    dest = (tmpdir / rel).resolve()
                    if tmpdir.resolve() not in dest.parents:
                        raise WorldError("不正なパスが含まれています")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(i) as src, open(dest, "wb") as out:
                        while chunk := src.read(1 << 20):
                            written += len(chunk)
                            if written > total or written > MAX_IMPORT_BYTES:
                                raise WorldError("展開後の大きさが申告と違います(不正な zip の可能性があります)")
                            out.write(chunk)
                (tmpdir / "levelname.txt").write_text(name, encoding="utf-8")
                if target.exists():
                    rollback = self.root / f".rollback-{name}-{uuid.uuid4().hex}"
                    os.replace(target, rollback)
                try:
                    os.replace(tmpdir, target)
                except BaseException:
                    if rollback is not None and rollback.exists() and not target.exists():
                        os.replace(rollback, target)
                        rollback = None
                    raise
                if rollback is not None:
                    shutil.rmtree(rollback, ignore_errors=True)
            finally:
                if tmpdir.exists():
                    shutil.rmtree(tmpdir, ignore_errors=True)
                # A rollback directory is intentionally retained if recovery itself
                # failed; __init__ will restore it on the next startup.
            return name

    # ---------------------------------------------------------------- copy / rename / delete
    def copy(self, name, new):
        with self.lock:
            if not self.exists(name):
                raise WorldError("ワールドがありません")
            if self.path(new).exists():
                raise WorldError("同じ名前のワールドがあります")
            if name == self.bds.active_world() and self.bds.state == "running":
                mc = self.export(name)
                try:
                    result = self.import_file(mc, new)
                finally:
                    shutil.rmtree(mc.parent, ignore_errors=True)
            else:
                shutil.copytree(self.path(name), self.path(new))
                (self.path(new) / "levelname.txt").write_text(new, encoding="utf-8")
                result = new
            self._invalidate_size(name, new)
            return result

    def rename(self, name, new):
        with self.lock:
            if not self.exists(name):
                raise WorldError("ワールドがありません")
            if name == self.bds.active_world():
                raise WorldError("サーバーで使用中のワールドは名前を変えられません")
            if self.path(new).exists():
                raise WorldError("同じ名前のワールドがあります")
            os.replace(self.path(name), self.path(new))
            (self.path(new) / "levelname.txt").write_text(new, encoding="utf-8")
            if (self.backups / name).exists() and not (self.backups / new).exists():
                os.replace(self.backups / name, self.backups / new)
            self._invalidate_size(name, new)
            return new

    def delete(self, name, confirm, backup=True):
        if confirm != name:
            raise WorldError("確認のためワールド名を正しく入力してください")
        with self.lock:  # serialize validation, backup and directory promotion as one operation
            if name == self.bds.active_world():
                raise WorldError("サーバーで使用中のワールドは削除できません。先に別のワールドに切り替えてください")
            if not self.exists(name):
                raise WorldError("ワールドがありません(すでに削除されています)")
            b = self.backup(name, "before-delete") if backup else None
            trash = self.root / f"{TRASH}{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{threading.get_ident()}"
            os.replace(self.path(name), trash)
            self._invalidate_size(name)
            shutil.rmtree(trash, ignore_errors=True)
            return {"ok": True, "backup": b.name if b else None}

    # ---------------------------------------------------------------- generation hooks
    def job_hooks(self):
        state = {}

        def world_path(name):
            return self.path(name)

        def before_commit(name):
            # Reserve the store for the complete generation write transaction.
            self.lock.acquire()
            try:
                state[name] = False
                if self.exists(name):
                    self.backup(name, "before-generate")
                self.bds.held.add(name)
                if name == self.bds.active_world() and self.bds.state in ("running", "starting"):
                    state[name] = True
                    if self.bds.stop() != "stopped":
                        self.bds.stop(force=True)
                other = self.bds.other_instance_running()
                if other:
                    self.bds.held.discard(name)
                    state.pop(name, None)
                    raise WorldError(f"別の bedrock_server(PID {other})がこのサーバーのフォルダで動いています。"
                                     "前に起動したアプリが終わっていない可能性があります。止めてから再開してください")
            except BaseException:
                self.lock.release()
                raise

        def after_commit(name):
            try:
                self.bds.held.discard(name)
                self._invalidate_size(name)
                if state.pop(name, False):
                    self.bds.start()
            finally:
                self.lock.release()

        def on_generated(name, project, result):
            self._invalidate_size(name)
            m = self.meta(name)
            d = project.to_dict()
            m["project"] = d
            m.setdefault("game", d.get("game"))
            m["generated"] = {"at": time.time(), "tiles": result.get("tiles"), "spawn": result.get("spawn"),
                              "bds_version": self.bds.status().get("version")}
            m["attribution"] = ["© OpenStreetMap contributors (ODbL)", "国土地理院 / AWS Terrain Tiles"]
            self.save_meta(name, m)
            prev = result.get("preview")
            if prev and Path(prev).exists():
                from PIL import Image
                im = Image.open(prev)
                im.thumbnail((512, 512))
                im.save(self.path(name) / THUMB)

        return {"world_path": world_path, "before_commit": before_commit, "after_commit": after_commit,
                "on_generated": on_generated}
