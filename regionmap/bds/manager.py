"""Run Bedrock Dedicated Server as a child process: start / stop / console / logs / players."""

import collections
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

EXE = "bedrock_server.exe" if sys.platform == "win32" else "bedrock_server"
RE_CONN = re.compile(r"Player connected: ([^,]*), xuid: ?(\d*)")
RE_DISC = re.compile(r"Player disconnected: ([^,]*), xuid: ?(\d*)")
RE_POS = re.compile(r"RMPOS (\[.*\])\s*$")
RE_SPAWN = re.compile(r"Player Spawned: (.+?) xuid: ?(\d*)")
RE_VER = re.compile(r"Version:? ([0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?)")


LOG_RETENTION_DAYS = 14
LOG_MAX_BYTES = 256 * 1024 * 1024


def read_properties(path):
    props = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line and not line.lstrip().startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    return props


def write_properties(path, updates):
    """Update keys in place (keeps comments/order); append missing keys."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    done = set()
    for i, line in enumerate(lines):
        if line and not line.lstrip().startswith("#") and "=" in line:
            k = line.split("=", 1)[0].strip()
            if k in updates:
                lines[i] = f"{k}={updates[k]}"
                done.add(k)
    for k, v in updates.items():
        if k not in done:
            lines.append(f"{k}={v}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


def _win_processes():
    """(pid, full executable path) of the processes Windows lets us query."""
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.OpenProcess.restype = wintypes.HANDLE
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        return []
    out = []
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            if e.szExeFile.lower() == EXE:
                h = k32.OpenProcess(0x1000, False, e.th32ProcessID)  # PROCESS_QUERY_LIMITED_INFORMATION
                if h:
                    buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
                    if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
                        out.append((int(e.th32ProcessID), buf.value))
                    k32.CloseHandle(h)
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    return out


class BDSManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dir = Path(cfg.bds_dir)
        self.proc = None
        self.state = "stopped"  # stopped | starting | running | stopping | crashed
        self.lines = collections.deque(maxlen=3000)
        self.seq = 0
        self.lock = threading.RLock()
        self.players = {}  # name -> {"xuid":..., "since":...}
        self.version = None
        self.on_spawn = []  # callbacks(name, xuid)
        self.on_started = []  # callbacks()
        self.on_before_start = []  # callbacks(), run before the process starts (e.g. write the map pack)
        self._stopping = False
        self.shutting_down = False  # set by the app on exit: never auto-restart then
        self.last_activity = 0.0  # time a player was last seen (connect / spawn / online)
        self._crashes = []
        self.held = set()  # worlds whose database is being rewritten: never start BDS on them
        self.positions = {}  # player name -> {"x", "y", "z", "d", "r", "t"} (map script, mappack.py)
        self.log_dir = cfg.data / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file_lock = threading.RLock()
        self._last_log_prune_day = None
        self._prune_logs()

    # ---------------------------------------------------------------- info
    @property
    def installed(self):
        return (self.dir / EXE).exists()

    @property
    def properties_path(self):
        return self.dir / "server.properties"

    def properties(self):
        return read_properties(self.properties_path) if self.properties_path.exists() else {}

    def active_world(self):
        return self.properties().get("level-name")

    def status(self):
        with self.lock:
            state = self.state
            players = sorted(self.players)
            version = self.version
            proc = self.proc
            pid = proc.pid if proc and proc.poll() is None else None
        return {"state": state, "installed": self.installed, "world": self.active_world(),
                "players": players, "version": version or self._version_from_notes(), "pid": pid}

    def _version_from_notes(self):
        p = self.dir / "release-notes.txt"
        if p.exists():
            m = RE_VER.search(p.read_text(encoding="utf-8", errors="ignore")[:4000])
            if m:
                return m.group(1)
        return None

    def other_instance_running(self):
        """Another bedrock_server (e.g. started by hand / screen, or left by an app that did not
        exit) using this folder: its PID, or None."""
        if sys.platform == "win32":
            own = self.proc.pid if self.proc else None
            exe = os.path.normcase(str((self.dir / EXE).resolve()))
            return next((pid for pid, path in _win_processes() if pid != own and os.path.normcase(path) == exe), None)
        for p in Path("/proc").iterdir():
            if not p.name.isdigit() or (self.proc and int(p.name) == self.proc.pid):
                continue
            try:
                if os.path.realpath(p / "cwd") == str(self.dir.resolve()) and \
                        (p / "comm").read_text().strip() == "bedrock_server":
                    return int(p.name)
            except OSError:
                continue
        return None

    # ---------------------------------------------------------------- logs
    def _prune_logs(self, now=None):
        """Remove expired or over-budget historical logs, preserving today's active file."""
        now = time.time() if now is None else now
        today = time.strftime("%Y%m%d", time.localtime(now))
        cutoff = now - max(0, LOG_RETENTION_DAYS) * 86400
        current = f"bds-{today}.log"
        try:
            files = sorted(
                (p for p in self.log_dir.glob("bds-????????.log") if p.is_file()),
                key=lambda p: (p.stat().st_mtime, p.name),
            )
            sizes = {}
            total = 0
            for path in files:
                try:
                    size = path.stat().st_size
                    sizes[path] = size
                    total += size
                except OSError:
                    continue
            for path in files:
                if path.name == current:
                    continue
                try:
                    expired = path.stat().st_mtime < cutoff
                    if expired or total > LOG_MAX_BYTES:
                        path.unlink(missing_ok=True)
                        total -= sizes.get(path, 0)
                except OSError:
                    continue
        except OSError:
            pass

    def _write_log_line(self, line):
        with self._log_file_lock:
            day = time.strftime("%Y%m%d")
            try:
                with open(self.log_dir / f"bds-{day}.log", "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                if day != self._last_log_prune_day:
                    self._prune_logs()
                    self._last_log_prune_day = day
            except OSError:
                pass

    def _add_line(self, line):
        m = RE_POS.search(line)
        if m:  # player positions from the map script (mappack.py): kept, not logged
            self._positions(m.group(1))
            return
        with self.lock:
            self.seq += 1
            self.lines.append((self.seq, time.time(), line))
        self._write_log_line(line)
        self._parse(line)

    def _parse(self, line):
        started_callbacks = []
        spawn_callbacks = []
        spawn = None
        now = time.time()
        with self.lock:
            if "Server started." in line:
                self.state = "running"
                started_callbacks = list(self.on_started)
            m = RE_VER.search(line)
            if m and "Version" in line and self.version is None:
                self.version = m.group(1)
            if self.players:
                self.last_activity = now
            m = RE_CONN.search(line)
            if m:
                self.players[m.group(1)] = {"xuid": m.group(2), "since": now}
                self.last_activity = now
            m = RE_DISC.search(line)
            if m:
                self.players.pop(m.group(1), None)
                self.last_activity = now
            m = RE_SPAWN.search(line)
            if m:
                name = m.group(1).strip()
                self.players.setdefault(name, {"xuid": m.group(2), "since": now})
                spawn_callbacks = list(self.on_spawn)
                spawn = (name, m.group(2))
        # Callbacks may call manager methods, so invoke them outside the state lock.
        for cb in started_callbacks:
            threading.Thread(target=self._safe, args=(cb,), daemon=True).start()
        if spawn is not None:
            for cb in spawn_callbacks:
                threading.Thread(target=self._safe, args=(cb, *spawn), daemon=True).start()

    def _positions(self, payload):
        try:
            rows = json.loads(payload)
        except ValueError:
            return
        now = time.time()
        pos = {}
        for r in rows if isinstance(rows, list) else []:
            try:
                pos[str(r["n"])[:32]] = {"x": float(r["x"]), "y": float(r["y"]), "z": float(r["z"]),
                                         "d": str(r.get("d", "overworld")).replace("minecraft:", ""),
                                         "r": float(r.get("r", 0.0)), "t": now}
            except (KeyError, TypeError, ValueError):
                continue
        with self.lock:
            self.positions = pos

    @staticmethod
    def _safe(cb, *a):
        try:
            cb(*a)
        except Exception as ex:  # a callback must never kill the reader
            print("BDS callback error:", ex, flush=True)

    def logs_since(self, seq):
        with self.lock:
            return [(s, t, l) for s, t, l in self.lines if s > seq]

    # ---------------------------------------------------------------- control
    def start(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return self.status()
            if not self.installed:
                raise RuntimeError("Bedrock Dedicated Server がインストールされていません")
            if self.active_world() in self.held:
                raise RuntimeError("ワールドを書き込み中です。生成が終わると自動で起動します")
            other = self.other_instance_running()
            if other:
                raise RuntimeError(f"別の bedrock_server(PID {other})がこのフォルダで動いています。先に止めてください")
            env = dict(os.environ)
            if sys.platform != "win32":
                env["LD_LIBRARY_PATH"] = str(self.dir)
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            self.players.clear()
            self.positions = {}
            for cb in self.on_before_start:
                self._safe(cb)
            self._stopping = False
            self.state = "starting"
            self._add_line(f"[regionmap] starting Bedrock server (world: {self.active_world()})")
            # Own session / process group: Ctrl+C or a SIGTERM aimed at the app must not kill BDS
            # directly - the app stops it with the "stop" command so the world is saved.
            self.proc = subprocess.Popen([str(self.dir / EXE)], cwd=self.dir, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1, env=env,
                                         creationflags=flags, start_new_session=sys.platform != "win32")
            threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        return self.status()

    def _reader(self, proc):
        for line in proc.stdout:
            self._add_line(line.rstrip("\r\n"))
        code = proc.wait()
        self._add_line(f"[regionmap] Bedrock server exited (code {code})")
        with self.lock:
            if proc is not self.proc:
                return
            self.players.clear()
            self.positions = {}
            stopping = self._stopping or self.shutting_down
            self.state = "stopped" if stopping else "crashed"
        if stopping:
            return
        now = time.time()
        self._crashes = [t for t in self._crashes if now - t < 600] + [now]
        if len(self._crashes) <= 3:
            self._add_line("[regionmap] restarting after an unexpected exit")
            time.sleep(3)
            try:
                self.start()
            except Exception as ex:
                self._add_line(f"[regionmap] restart failed: {ex}")
        else:
            self._add_line("[regionmap] crashed repeatedly; automatic restart disabled")

    def command(self, line):
        line = re.sub(r"[\r\n]+", " ", str(line)).strip()[:400]
        if not line:
            return False
        with self.lock:
            if not self.proc or self.proc.poll() is not None:
                raise RuntimeError("サーバーが動いていません")
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        return True

    def stop(self, timeout=30, force=False):
        """Graceful stop (saves the world). Returns 'stopped' or 'timeout' (still running)."""
        with self.lock:
            p = self.proc
            if not p or p.poll() is not None:
                self.state = "stopped"
                return "stopped"
            self._stopping = True
            self.state = "stopping"
            try:
                self.command("stop")
            except (RuntimeError, OSError):
                pass
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            if not force:
                return "timeout"
            p.kill()
            p.wait(10)
            self._add_line("[regionmap] Bedrock server was killed")
        with self.lock:
            self.state = "stopped"
        return "stopped"

    def restart(self):
        r = self.stop()
        if r != "stopped":
            return r
        self.start()
        return "started"

    def wait_running(self, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                state = self.state
            if state == "running":
                return True
            if state in ("stopped", "crashed"):
                return False
            time.sleep(0.2)
        return False

    def query(self, cmd, pattern, timeout=10):
        """Send a command and wait for an output line matching `pattern` (regex)."""
        with self.lock:
            start = self.seq
        self.command(cmd)
        end = time.time() + timeout
        rx = re.compile(pattern)
        while time.time() < end:
            for s, t, l in self.logs_since(start):
                if rx.search(l):
                    return l
            time.sleep(0.2)
        return None
