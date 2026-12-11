"""Check a generated world with a real BDS: load it in a throw-away copy of the server
(different port, no LAN broadcast) and let BDS `testforblock` sample columns."""

import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from ..bedrock import leveldb, world

EXE = "bedrock_server.exe" if sys.platform == "win32" else "bedrock_server"


def _is_sub(k):
    return len(k) == 10 and k[8] == 0x2F and not k[:1].isalpha()


def expectations(world_dir, n=8, seed=1, chunks=None):
    """Pick n columns and return [(x, y, z, block_name)] for the top block and one block below.
    Streams the database (keys first, then only the chosen chunks) so big worlds fit in memory."""
    dbp = Path(world_dir) / "db"
    if chunks is None:
        chunks = sorted({world.chunk_prefix(k)[:2] for k, _, _ in leveldb.iter_db(dbp, _is_sub)})
    rnd = random.Random(seed)
    pick = rnd.sample(chunks, min(n, len(chunks), 9))
    wanted = {(cx, cz) for cx, cz in pick}
    db = leveldb.read_db(dbp, lambda k: _is_sub(k) and world.chunk_prefix(k)[:2] in wanted)
    out = []
    for cx, cz in pick:
        lx, lz = rnd.randrange(16), rnd.randrange(16)
        col = []
        for cy in range(world.MIN_Y // 16, world.MAX_Y // 16):
            v = db.get(world.chunk_key(cx, cz, 0x2F, cy))
            if v is None:
                continue
            _, ids, pal = world.decode_subchunk(v)
            for ly in range(16):
                name = pal[ids[lx, ly, lz]]["name"]
                if name != "minecraft:air":
                    col.append((cy * 16 + ly, name))
        if not col:
            continue
        x, z = cx * 16 + lx, cz * 16 + lz
        y, name = col[-1]
        out.append((x, y, z, name))
        y2, name2 = col[len(col) // 2]
        out.append((x, y2, z, name2))
        out.append((x, y + 1, z, "minecraft:air"))
    return out


def run(world_dir, bds_dir, n=8, port=19300, timeout=120, log=print, chunks=None, exp=None):
    """Return {'ok': bool, 'checked': int, 'failed': [...], 'errors': [...]}.
    `exp`: explicit [(x, y, z, "name" or "name [states]")] instead of sampled columns."""
    world_dir, bds_dir = Path(world_dir), Path(bds_dir)
    if exp is None:
        exp = expectations(world_dir, n, chunks=chunks)
    tmp = Path(tempfile.mkdtemp(prefix="rm_verify_"))
    try:
        for p in bds_dir.iterdir():
            if p.name in ("worlds", "keys", "logs") or p.suffix == ".log":
                continue
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, tmp / p.name)
        shutil.copytree(world_dir, tmp / "worlds" / "verify")
        props = (tmp / "server.properties").read_text(encoding="utf-8")
        for k, v in {"level-name": "verify", "server-port": str(port), "server-portv6": str(port + 1),
                     "enable-lan-visibility": "false", "server-udp-ports": f"{port + 50}-{port + 51}",
                     "online-mode": "false", "allow-list": "false"}.items():
            props = re.sub(rf"^{re.escape(k)}=.*$", f"{k}={v}", props, flags=re.M)
        (tmp / "server.properties").write_text(props, encoding="utf-8")
        env = {"LD_LIBRARY_PATH": str(tmp)}
        proc = subprocess.Popen([str(tmp / EXE)], cwd=tmp, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        lines = []

        def reader():
            for line in proc.stdout:
                lines.append(line.rstrip())

        th = threading.Thread(target=reader, daemon=True)
        th.start()

        def wait_for(pat, t):
            end = time.time() + t
            while time.time() < end:
                if any(re.search(pat, l) for l in lines):
                    return True
                time.sleep(0.2)
            return False

        def send(cmd):
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()

        if not wait_for(r"Server started", timeout):
            proc.kill()
            return {"ok": False, "checked": 0, "failed": [], "errors": ["BDS did not start"] + lines[-20:]}
        cols = sorted({(x, z) for x, _, z, _ in exp})
        for i, (x, z) in enumerate(cols[:10]):
            send(f"tickingarea add circle {x} 0 {z} 1 v{i} true")
        time.sleep(min(40, 8 + 3 * len(cols)))
        mark = len(lines)
        for x, y, z, name in exp:
            send(f"testforblock {x} {y} {z} {name.split(':', 1)[1] if name.startswith('minecraft:') else name}")
        time.sleep(3)
        out = lines[mark:]
        ok_lines = [l for l in out if "Successfully found the block" in l]
        failed = [l for l in out if re.search(r"ERROR\].*(block at|outside of the world)", l)]
        for i in range(len(cols[:10])):
            send(f"tickingarea remove v{i}")
        send("stop")
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        errors = [l for l in lines if "ERROR" in l and "testforblock" not in l and "block at" not in l
                  and "outside of the world" not in l and "Ticking area" not in l and "TRANSPORT" not in l]
        res = {"ok": len(ok_lines) == len(exp) and not failed, "checked": len(exp), "passed": len(ok_lines),
               "failed": failed, "errors": errors[:20], "lines": out}
        log(f"BDS verification: {res['passed']}/{res['checked']} passed")
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
