"""Write generated tiles into a Bedrock world (own LevelDB writer, no third-party world library).

Tiles are first staged as record files in a job directory (so a job can resume),
then the world's database is rewritten once in commit().
"""

import shutil
import struct
from pathlib import Path

from .bedrock import leveldb, nbt, world
from .blocks import AIR, PALETTE

TEMPLATE = Path(__file__).resolve().parent / "resources" / "empty_world"


def tile_name(tx0, tz0):
    return f"t_{tx0}_{tz0}.rec"


class Stager:
    """Stores the chunk records of each generated tile in `stage_dir`."""

    def __init__(self, stage_dir, biome_id=4):
        self.dir = Path(stage_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.palette = [world.block_nbt(n) for n, _ in PALETTE]
        self.biome = biome_id

    def done(self, tx0, tz0):
        return (self.dir / tile_name(tx0, tz0)).exists()

    def stage(self, tx0, tz0, vol):
        out = bytearray()
        T = vol.shape[0]
        for ci in range(T // 16):
            for cj in range(T // 16):
                cx, cz = (tx0 >> 4) + ci, (tz0 >> 4) + cj
                sub = vol[ci * 16:(ci + 1) * 16, :, cj * 16:(cj + 1) * 16]
                for k, v in world.chunk_records(cx, cz, sub, self.palette, AIR, self.biome):
                    out += struct.pack("<II", len(k), len(v)) + k + v
        p = self.dir / tile_name(tx0, tz0)
        tmp = p.with_suffix(".part")
        tmp.write_bytes(bytes(out))
        tmp.replace(p)

    def records(self):
        for p in sorted(self.dir.glob("t_*.rec")):
            data = p.read_bytes()
            pos = 0
            while pos < len(data):
                kl, vl = struct.unpack_from("<II", data, pos)
                pos += 8
                yield data[pos:pos + kl], data[pos + kl:pos + kl + vl]
                pos += kl + vl


def ensure_world(world_path, level_name=None):
    path = Path(world_path)
    if not (path / "level.dat").exists():
        if not (TEMPLATE / "level.dat").exists():
            raise FileNotFoundError(f"empty world template missing: {TEMPLATE}")
        shutil.copytree(TEMPLATE, path, dirs_exist_ok=True)
        (path / "levelname.txt").write_text(level_name or path.name, encoding="utf-8")
    return path


# Chunk record tags that may exist for a chunk (BDS and ours); all are removed when a chunk is replaced.
_CHUNK_TAGS = list(range(0x2B, 0x42)) + [0x76]
INCREMENTAL_MAX_TILES = 64  # beyond this a full rewrite gives a tidier database


def _tombstones(prefixes, keep):
    for cx, cz, dim in prefixes:
        for tag in _CHUNK_TAGS:
            if tag == 0x2F:
                for cy in range(world.MIN_Y // 16, world.MAX_Y // 16):
                    k = world.chunk_key(cx, cz, tag, cy, dim)
                    if k not in keep:
                        yield k
            else:
                k = world.chunk_key(cx, cz, tag, None, dim)
                if k not in keep:
                    yield k


OLD_ACTOR_KEYS = (b"actorprefix", b"digp")  # entities and the per-chunk lists of them


def _players_to_spawn(db, spawn):
    """(key, value) of every saved player moved to `spawn` (x, y, z), in the overworld."""
    if not spawn:
        return
    x, y, z = spawn
    for k, v in leveldb.read_db(db, want=lambda k: k.startswith(b"player_server_")).items():
        try:
            name, root, _ = nbt.loads(v)
        except Exception:  # an unreadable record: leave it as it is
            continue
        if not isinstance(root, dict) or "Pos" not in root:
            continue
        root["Pos"] = [nbt.Float(x + 0.5), nbt.Float(y + 1.62), nbt.Float(z + 0.5)]
        if "Motion" in root:
            root["Motion"] = [nbt.Float(0.0)] * 3
        root["DimensionId"] = nbt.Int(0)
        for kk in ("SpawnX", "SpawnY", "SpawnZ"):  # a bed or respawn anchor of the old world
            if kk in root:
                root[kk] = nbt.Int(-2147483648)
        yield k, nbt.dumps(root, name)


def commit(world_path, stager, spawn=None, level_name=None, extra_level=None, mode="auto", new_terrain=False):
    """Write the staged chunks into the world (replacing those chunks entirely).

    mode "append": add new tables + tombstones (fast, the old database is not rewritten);
    "rewrite": write a complete new database; "auto": append for small updates of existing worlds.
    new_terrain: the whole map was generated again - players saved in the old world are moved to
    the spawn (their last position belongs to the old terrain) and the old world's creatures go."""
    path = ensure_world(world_path, level_name)
    n_tiles = len(list(stager.dir.glob("t_*.rec")))
    fresh = not any((path / "db").glob("*.ldb"))
    if new_terrain and not fresh:
        mode = "rewrite"
    if mode == "auto":
        mode = "append" if (not fresh and n_tiles <= INCREMENTAL_MAX_TILES) else "rewrite"
    if mode == "append":
        puts, replaced = {}, set()
        for k, v in stager.records():
            replaced.add(world.chunk_prefix(k))
            puts[k] = v
        stats = leveldb.append(path / "db", puts, _tombstones(replaced, puts))
    else:
        db = leveldb.DBRewriter(path / "db", base_db=path / "db")
        replaced = set()
        for k, v in stager.records():
            replaced.add(world.chunk_prefix(k))
            db.put(k, v)
        if new_terrain and not fresh:
            for k, v in _players_to_spawn(path / "db", spawn):
                db.put(k, v)
            db.drop_base = lambda k: ((world.is_chunk_key(k) and world.chunk_prefix(k) in replaced)
                                      or k.startswith(OLD_ACTOR_KEYS))
        else:
            db.drop_base = lambda k: world.is_chunk_key(k) and world.chunk_prefix(k) in replaced
        stats = db.finish()
    stats["mode"] = mode
    ver, root = world.read_level_dat(path / "level.dat")
    if spawn:
        root["SpawnX"], root["SpawnY"], root["SpawnZ"] = (nbt.Int(int(v)) for v in spawn)
    root["Generator"] = nbt.Int(2)  # flat outside the generated area
    name = level_name or ((path / "levelname.txt").read_text(encoding="utf-8").strip()
                          if (path / "levelname.txt").exists() else path.name)
    root["LevelName"] = name
    for k, v in (extra_level or {}).items():
        root[k] = v
    world.write_level_dat(path / "level.dat", ver, root)
    return stats
