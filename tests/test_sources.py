from shapely.geometry import box

from regionmap import osm
from regionmap.region import Region
from regionmap.sources import mvt


def _zz(n):
    return (n << 1) ^ (n >> 31)


def test_mvt_geometry_polygon():
    # MoveTo(1) (2,2), LineTo(3) (+3,0) (0,+3) (-3,0), ClosePath
    cmds = [9, _zz(2), _zz(2), (3 << 3) | 2, _zz(3), 0, 0, _zz(3), _zz(-3), 0, 15]
    parts = mvt._geometry(cmds)
    assert parts == [[(2, 2), (5, 2), (5, 5), (2, 5), (2, 2)]]
    assert mvt.ring_area(parts[0]) > 0  # clockwise in screen coordinates = exterior


def test_mvt_decode_roundtrip_minimal():
    # hand-built tile: layer "BldA" with one polygon feature and one int tag
    def varint(v):
        out = bytearray()
        while v >= 0x80:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
        return bytes(out)

    def field(num, wt, payload):
        if wt == 0:
            return varint((num << 3) | 0) + varint(payload)
        return varint((num << 3) | 2) + varint(len(payload)) + payload

    geom = b"".join(varint(c) for c in [9, _zz(2), _zz(2), (3 << 3) | 2, _zz(3), 0, 0, _zz(3), _zz(-3), 0, 15])
    feature = field(2, 2, varint(0) + varint(0)) + field(3, 0, 3) + field(4, 2, geom)
    value = field(4, 0, 3101)  # int value
    layer = field(1, 2, b"BldA") + field(2, 2, feature) + field(3, 2, b"vt_code") + field(4, 2, value) + field(5, 0, 4096)
    tile = field(3, 2, layer)
    d = mvt.decode(tile)
    f = d["BldA"]["features"][0]
    assert d["BldA"]["extent"] == 4096 and f["type"] == 3 and f["props"] == {"vt_code": 3101}


def test_split_block_into_houses():
    block = box(0, 0, 120, 30)  # 120 m x 30 m generalised block
    houses = osm._split_block(block, 1.0, "test")
    assert len(houses) >= 6
    for h in houses:
        assert block.contains(h)
        assert 60 <= h.area <= 130
    # no overlaps between houses
    for i, a in enumerate(houses):
        for b in houses[i + 1:]:
            assert a.intersection(b).area < 1e-6


def test_gsi_pieces_cut_by_tile_edge_are_merged():
    r = Region(bbox=(38.85, 141.34, 38.86, 141.35), projection="equirect")
    lat0, lon0 = r.lat0, r.lon0
    d = 0.0001
    # one 20 m house split exactly at lon0 into two pieces flagged as edge pieces
    left = {"rings": [[(lon0 - d, lat0), (lon0, lat0), (lon0, lat0 + d), (lon0 - d, lat0 + d), (lon0 - d, lat0)]],
            "code": 3101, "edge": True, "id": "a"}
    right = {"rings": [[(lon0, lat0), (lon0 + d, lat0), (lon0 + d, lat0 + d), (lon0, lat0 + d), (lon0, lat0)]],
             "code": 3101, "edge": True, "id": "b"}
    f = osm.Features()
    from regionmap import params as P
    n = osm.add_gsi_buildings(f, [left, right], r, P.resolve())
    assert n == 1 and f.buildings[0].source == "gsi"


def test_osm_cells_are_world_aligned():
    from regionmap.sources import osm_fetch as F
    a = F.cells((38.80, 141.30, 38.84, 141.34))
    b = F.cells((38.81, 141.31, 38.86, 141.36))
    assert set(a) & set(b)  # overlapping areas share cells (and their cache)
    for i, j in a:
        s, w, n, e = F.cell_bbox(i, j)
        assert abs(n - s - F.CELL_DEG) < 1e-9 and abs(e - w - F.CELL_DEG) < 1e-9


class _Resp:
    def __init__(self, code, data=None):
        import json
        self.status_code, self._d = code, data or {}
        self.headers = {}
        self._body = json.dumps(self._d).encode()

    def iter_content(self, chunk_size=65536):
        yield self._body

    def close(self):
        pass


def test_osm_split_and_rate_limit(monkeypatch):
    from regionmap.sources import osm_fetch as F
    calls = []

    def post(url, data, timeout, headers, stream=False):
        calls.append(url)
        q = data["data"]
        if len(calls) == 1:
            return _Resp(429)
        if "38.8,141.3,38.85,141.35" in q:  # the whole cell: too dense
            return _Resp(200, {"remark": "runtime error: Query run out of memory using about 64 MB of RAM."})
        return _Resp(200, {"elements": [{"type": "node", "id": len(calls)}], "osm3s": {}})

    monkeypatch.setattr(F.requests, "post", post)
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    d = F._fetch_split((38.8, 141.3, 38.85, 141.35))
    assert calls[0] == calls[1]  # 429 -> retried on the same server
    assert len(d["elements"]) == 4  # four quarters


def _write_many(args):
    from regionmap.sources.cachefile import atomic_write
    path, payload = args
    for _ in range(50):
        atomic_write(path, payload)
    return True


def test_atomic_write_concurrent_processes(tmp_path):
    """Several workers writing the same cache tile at once (the 6264.part crash)."""
    import multiprocessing as mp
    target = tmp_path / "dem" / "14" / "1" / "2.png"
    payload = b"x" * 100_000
    with mp.get_context("spawn").Pool(4) as pool:
        assert all(pool.map(_write_many, [(str(target), payload)] * 8))
    assert target.read_bytes() == payload
    assert not list(target.parent.glob("*.part"))


def test_old_shared_tmp_name_was_racy(tmp_path):
    """Documents the bug: two writers sharing one temp name -> the second rename fails."""
    import pytest
    p = tmp_path / "t.png"
    tmp = p.with_suffix(".part")
    tmp.write_bytes(b"a")   # writer 1
    tmp.write_bytes(b"b")   # writer 2 (same temp file)
    tmp.replace(p)          # writer 1 renames
    with pytest.raises(FileNotFoundError):
        tmp.replace(p)      # writer 2: the temp file is gone
