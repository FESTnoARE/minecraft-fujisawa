import struct

import numpy as np

from regionmap.bedrock import leveldb, nbt, world


def test_nbt_roundtrip():
    value = {"name": "minecraft:wheat", "states": {"growth": nbt.Int(7), "flag": nbt.Byte(1)},
             "version": nbt.Int(world.BLOCK_VERSION), "list": [nbt.Short(1), nbt.Short(2)],
             "s": "藤沢", "f": nbt.Float(1.5), "l": nbt.Long(-5), "arr": b"\x01\x02"}
    data = nbt.dumps(value)
    name, out, end = nbt.loads(data)
    assert name == "" and end == len(data)
    assert out == value


def test_subchunk_roundtrip():
    rng = np.random.default_rng(1)
    palette = [world.block_nbt(n) for n in ("air", "stone", "dirt", "grass_block", "water")]
    for n_used in (1, 2, 5):
        ids = rng.integers(0, n_used, size=(16, 16, 16)).astype(np.uint16)
        data = world.encode_subchunk(-3, ids, palette)
        cy, local, pal = world.decode_subchunk(data)
        names = np.array([p["name"] for p in pal])[local]
        expect = np.array([nbt.loads(palette[i])[1]["name"] for i in range(5)])[ids]
        assert cy == -3
        assert (names == expect).all()


def test_subchunk_index_order():
    """Block (x, y, z) must land at word index (x*16 + z)*16 + y."""
    palette = [world.block_nbt("air"), world.block_nbt("stone")]
    ids = np.zeros((16, 16, 16), dtype=np.uint16)
    ids[3, 5, 7] = 1
    data = world.encode_subchunk(0, ids, palette)
    words = np.frombuffer(data, dtype="<u4", count=128, offset=4)  # 1 bit per block
    i = (3 * 16 + 7) * 16 + 5
    assert words[i // 32] == 1 << (i % 32)
    assert words.sum() == words[i // 32]


def test_leveldb_rewrite_roundtrip(tmp_path):
    db = tmp_path / "db"
    w = leveldb.DBRewriter(db)
    entries = {struct.pack("<ii", i, -i) + b"\x2f\x00": bytes([i % 256]) * (i % 700) for i in range(3000)}
    for k, v in entries.items():
        w.put(k, v)
    w.put(b"BiomeData", b"x")
    stats = w.finish()
    got = leveldb.read_db(db)
    assert stats["entries"] == len(entries) + 1
    assert got[b"BiomeData"] == b"x"
    assert all(got[k] == v for k, v in entries.items())

    # rewrite on top: drop some keys, override one, keep the rest
    w2 = leveldb.DBRewriter(db, base_db=db)
    w2.drop_base = lambda k: k.startswith(struct.pack("<i", 5))
    w2.put(b"BiomeData", b"y")
    w2.finish()
    got = leveldb.read_db(db)
    assert got[b"BiomeData"] == b"y"
    assert struct.pack("<ii", 5, -5) + b"\x2f\x00" not in got
    assert got[struct.pack("<ii", 6, -6) + b"\x2f\x00"] == entries[struct.pack("<ii", 6, -6) + b"\x2f\x00"]


def test_log_records_span_blocks(tmp_path):
    p = tmp_path / "x.log"
    w = leveldb.LogWriter(p)
    recs = [bytes([i]) * n for i, n in enumerate((10, 40000, 5, 70000, 32761))]
    for r in recs:
        w.add(r)
    w.close()
    assert list(leveldb.read_log_records(p)) == recs


def test_crc32c_known_value():
    assert leveldb.crc32c(b"123456789") == 0xE3069283


def test_leveldb_append_overrides_and_deletes(tmp_path):
    db = tmp_path / "db"
    w = leveldb.DBRewriter(db)
    for i in range(500):
        w.put(struct.pack("<ii", i, 0) + b"\x2f\x00", b"old%d" % i)
    w.put(b"BiomeData", b"keep")
    w.finish()
    # a live log with newer writes than the manifest (as BDS leaves it)
    st = leveldb.read_manifest(db)
    lw = leveldb.LogWriter(db / f"{st['log']:06d}.log", append=True)
    batch = struct.pack("<QI", st["last_seq"] + 1, 1) + bytes([1]) + bytes([9]) + struct.pack("<ii", 7, 0) + b"\x2f" + bytes([3]) + b"log"
    lw.add(batch)
    # a log entry for a key we replace: our new value must win
    batch2 = struct.pack("<QI", st["last_seq"] + 2, 1) + bytes([1]) + bytes([10]) + struct.pack("<ii", 3, 0) + b"\x2f\x00" + bytes([5]) + b"stale"
    lw.add(batch2)
    lw.close()
    stats = leveldb.append(db, {struct.pack("<ii", 3, 0) + b"\x2f\x00": b"new3"},
                           deletes=[struct.pack("<ii", 4, 0) + b"\x2f\x00", b"absent-key"])
    got = leveldb.read_db(db)
    assert got[struct.pack("<ii", 3, 0) + b"\x2f\x00"] == b"new3"
    assert struct.pack("<ii", 4, 0) + b"\x2f\x00" not in got
    assert got[struct.pack("<ii", 5, 0) + b"\x2f\x00"] == b"old5"
    assert got[struct.pack("<ii", 7, 0) + b"\x2f"] == b"log"
    assert got[b"BiomeData"] == b"keep" and stats["tables"] == 1
    seq, st2 = leveldb.max_sequence(db)
    assert seq > st["last_seq"] + 2
    assert st2["log"] != st["log"]  # switched to a fresh log
    # the old log is no longer consulted
    assert leveldb.read_db(db)[struct.pack("<ii", 3, 0) + b"\x2f\x00"] == b"new3"


def _player(x, y, z):
    return nbt.dumps({"Pos": [nbt.Float(x), nbt.Float(y), nbt.Float(z)], "DimensionId": nbt.Int(1),
                      "SpawnX": nbt.Int(5), "SpawnY": nbt.Int(70), "SpawnZ": nbt.Int(5),
                      "Inventory": [{"Name": "minecraft:stone", "Count": nbt.Byte(3)}]})


def _world_with_old_play(tmp_path):
    """A generated world someone has played in: a saved player far away and a creature."""
    from regionmap import writer
    w = tmp_path / "w"
    st = writer.Stager(tmp_path / "s1")
    st.stage(0, 0, np.zeros((16, 384, 16), np.uint16))
    writer.commit(w, st, spawn=(1, 70, 1))
    leveldb.append(w / "db", {b"player_server_abc": _player(300.5, 93.0, -229.0),
                              b"actorprefix\x00\x00\x00\x01\x00\x00\x00\x02": b"zombie",
                              b"digp\x00\x00\x00\x00\x00\x00\x00\x00": b"\x00\x00\x00\x01\x00\x00\x00\x02"})
    return w


def test_whole_map_regeneration_moves_players_to_spawn(tmp_path):
    from regionmap import writer
    w = _world_with_old_play(tmp_path)
    st = writer.Stager(tmp_path / "s2")
    st.stage(0, 0, np.zeros((16, 384, 16), np.uint16))
    writer.commit(w, st, spawn=(527, 51, -3734), new_terrain=True)
    d = leveldb.read_db(w / "db", want=lambda k: not world.is_chunk_key(k))
    _, p, _ = nbt.loads(d[b"player_server_abc"])
    assert [round(v.v, 2) for v in p["Pos"]] == [527.5, 52.62, -3733.5]
    assert p["DimensionId"].v == 0 and p["SpawnX"].v == -2147483648
    assert p["Inventory"][0]["Name"] == "minecraft:stone"  # inventories stay
    assert not any(k.startswith((b"actorprefix", b"digp")) for k in d)  # the old world's creatures go


def test_partial_regeneration_keeps_players_where_they_are(tmp_path):
    from regionmap import writer
    w = _world_with_old_play(tmp_path)
    st = writer.Stager(tmp_path / "s2")
    st.stage(0, 0, np.zeros((16, 384, 16), np.uint16))
    writer.commit(w, st, spawn=(527, 51, -3734))
    d = leveldb.read_db(w / "db", want=lambda k: not world.is_chunk_key(k))
    _, p, _ = nbt.loads(d[b"player_server_abc"])
    assert round(p["Pos"][0].v, 1) == 300.5
    assert b"actorprefix\x00\x00\x00\x01\x00\x00\x00\x02" in d


def test_rewrite_replaces_a_database_with_subfolders(tmp_path):
    """BDS leaves a "lost" folder in the database: the old database must still go."""
    from regionmap import writer
    w = tmp_path / "w"
    st = writer.Stager(tmp_path / "s1")
    st.stage(0, 0, np.zeros((16, 384, 16), np.uint16))
    writer.commit(w, st, spawn=(1, 70, 1))
    (w / "db" / "lost").mkdir()
    (w / "db" / "lost" / "000001.log").write_bytes(b"x")
    st2 = writer.Stager(tmp_path / "s2")
    st2.stage(0, 0, np.zeros((16, 384, 16), np.uint16))
    writer.commit(w, st2, spawn=(1, 70, 1), mode="rewrite")
    assert not (w / "db.old").exists() and not (w / "db" / "lost").exists()
