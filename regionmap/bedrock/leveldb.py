"""Minimal LevelDB reader/writer compatible with Minecraft Bedrock's LevelDB fork.

Pure Python (no native extension) so it behaves the same on Linux and Windows.

Reading: CURRENT -> MANIFEST (version edits) -> live table files + the current log.
Writing: the whole database is rewritten as sorted, non-overlapping table files on a
single level plus a fresh MANIFEST/CURRENT. Entries are first spilled into 256 bucket
files keyed by the first key byte, so the final sort only needs one bucket in memory.

Bedrock block compression ids: 0 = none, 2 = zlib, 4 = raw deflate ("zlib raw").
"""

import os
import struct
import zlib
from pathlib import Path

# ---------------------------------------------------------------- crc32c
_POLY = 0x82F63B78
_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ _POLY if _c & 1 else _c >> 1
    _TABLE.append(_c)

try:  # optional fast path (Apache-2.0)
    import google_crc32c as _gcrc

    def crc32c(data, crc=0):
        return _gcrc.extend(crc, data) if crc else _gcrc.value(data)
except ImportError:  # pragma: no cover - depends on environment
    def crc32c(data, crc=0):
        crc ^= 0xFFFFFFFF
        t = _TABLE
        for b in data:
            crc = t[(crc ^ b) & 0xFF] ^ (crc >> 8)
        return crc ^ 0xFFFFFFFF


def _mask(crc):
    return ((((crc >> 15) | (crc << 17)) & 0xFFFFFFFF) + 0xA282EAD8) & 0xFFFFFFFF


# ---------------------------------------------------------------- varints
def _put_varint(out, v):
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)


def _get_varint(buf, pos):
    shift = result = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _put_bytes(out, b):
    _put_varint(out, len(b))
    out += b


def _get_bytes(buf, pos):
    n, pos = _get_varint(buf, pos)
    return bytes(buf[pos:pos + n]), pos + n


# ---------------------------------------------------------------- log files
BLOCK = 32768
FULL, FIRST, MIDDLE, LAST = 1, 2, 3, 4


def read_log_records(path):
    data = Path(path).read_bytes()
    pos, frag = 0, b""
    while pos + 7 <= len(data):
        off = pos % BLOCK
        if BLOCK - off < 7:
            pos += BLOCK - off
            continue
        crc, length, typ = struct.unpack_from("<IHB", data, pos)
        if typ == 0 and length == 0:  # zero padding / preallocated space
            pos += BLOCK - off
            continue
        body = data[pos + 7:pos + 7 + length]
        pos += 7 + length
        if len(body) < length:
            break  # truncated tail
        if typ == FULL:
            yield body
        elif typ == FIRST:
            frag = body
        elif typ == MIDDLE:
            frag += body
        elif typ == LAST:
            yield frag + body
            frag = b""


class LogWriter:
    def __init__(self, path, append=False):
        if append:
            size = Path(path).stat().st_size
            self.f = open(path, "ab")
            self.off = size % BLOCK  # continue inside the current 32 KiB block
        else:
            self.f = open(path, "wb")
            self.off = 0

    def add(self, rec):
        first = True
        while True:
            left = BLOCK - self.off
            if left < 7:
                self.f.write(b"\0" * left)
                self.off = 0
                left = BLOCK
            n = min(len(rec), left - 7)
            chunk, rec = rec[:n], rec[n:]
            typ = (FULL if first else LAST) if not rec else (FIRST if first else MIDDLE)
            crc = _mask(crc32c(bytes([typ]) + chunk))
            self.f.write(struct.pack("<IHB", crc, len(chunk), typ) + chunk)
            self.off += 7 + len(chunk)
            first = False
            if not rec:
                return

    def close(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()


def _parse_batch(rec):
    seq, count = struct.unpack_from("<QI", rec, 0)
    pos = 12
    for i in range(count):
        typ = rec[pos]
        pos += 1
        key, pos = _get_bytes(rec, pos)
        if typ == 1:
            val, pos = _get_bytes(rec, pos)
        else:
            val = None
        yield seq + i, key, val


# ---------------------------------------------------------------- tables
MAGIC = 0xDB4775248B80FB57


def _decompress(typ, data):
    if typ == 0:
        return data
    if typ == 2:
        return zlib.decompress(data)
    if typ == 4:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported block compression {typ}")


def _read_block(data, off, size):
    raw = data[off:off + size]
    typ = data[off + size]
    return _decompress(typ, raw)


def _block_entries(block):
    n_restarts = struct.unpack_from("<I", block, len(block) - 4)[0]
    end = len(block) - 4 - 4 * n_restarts
    pos, key = 0, b""
    while pos < end:
        shared, pos = _get_varint(block, pos)
        non_shared, pos = _get_varint(block, pos)
        vlen, pos = _get_varint(block, pos)
        key = key[:shared] + block[pos:pos + non_shared]
        pos += non_shared
        yield bytes(key), bytes(block[pos:pos + vlen])
        pos += vlen


def read_table(path):
    """Yield (user_key, seq, value_or_None) for every entry in a table file."""
    data = Path(path).read_bytes()
    footer = data[-48:]
    if struct.unpack_from("<Q", footer, 40)[0] != MAGIC:
        raise ValueError(f"bad table magic in {path}")
    p = 0
    _, p = _get_varint(footer, p)
    _, p = _get_varint(footer, p)
    idx_off, p = _get_varint(footer, p)
    idx_size, p = _get_varint(footer, p)
    for _, handle in _block_entries(_read_block(data, idx_off, idx_size)):
        off, q = _get_varint(handle, 0)
        size, q = _get_varint(handle, q)
        for ikey, val in _block_entries(_read_block(data, off, size)):
            tag = struct.unpack_from("<Q", ikey, len(ikey) - 8)[0]
            yield ikey[:-8], tag >> 8, (val if tag & 0xFF == 1 else None)


class TableWriter:
    """Writes one table file. Keys must be added in ascending order."""

    def __init__(self, path, compression=4, block_size=4096, restart_interval=16):
        self.f = open(path, "wb")
        self.comp = compression
        self.block_size = block_size
        self.restart_interval = restart_interval
        self.offset = 0
        self.index = []  # (last_key, handle)
        self.smallest = self.largest = None
        self._reset_block()
        self.size = 0

    def _reset_block(self):
        self.buf = bytearray()
        self.restarts = [0]
        self.counter = 0
        self.last_key = b""

    def add(self, ikey, value):
        if self.smallest is None:
            self.smallest = ikey
        self.largest = ikey
        shared = 0
        if self.counter < self.restart_interval:
            m = min(len(ikey), len(self.last_key))
            while shared < m and ikey[shared] == self.last_key[shared]:
                shared += 1
        else:
            self.restarts.append(len(self.buf))
            self.counter = 0
        _put_varint(self.buf, shared)
        _put_varint(self.buf, len(ikey) - shared)
        _put_varint(self.buf, len(value))
        self.buf += ikey[shared:]
        self.buf += value
        self.last_key = ikey
        self.counter += 1
        if len(self.buf) >= self.block_size:
            self._flush_block()

    def _write_raw_block(self, contents, comp):
        if comp == 4:
            c = zlib.compressobj(6, zlib.DEFLATED, -15)
            body = c.compress(bytes(contents)) + c.flush()
            if len(body) >= len(contents):
                body, comp = bytes(contents), 0
        else:
            body = bytes(contents)
        trailer = bytes([comp])
        crc = _mask(crc32c(trailer, crc32c(body)))
        self.f.write(body + trailer + struct.pack("<I", crc))
        handle = bytearray()
        _put_varint(handle, self.offset)
        _put_varint(handle, len(body))
        self.offset += len(body) + 5
        return bytes(handle)

    def _finish_block(self, buf, restarts):
        for r in restarts:
            buf += struct.pack("<I", r)
        buf += struct.pack("<I", len(restarts))
        return buf

    def _flush_block(self):
        if not self.buf:
            return
        block = self._finish_block(self.buf, self.restarts)
        handle = self._write_raw_block(block, self.comp)
        self.index.append((self.last_key, handle))
        self._reset_block()

    def finish(self):
        self._flush_block()
        meta = self._write_raw_block(self._finish_block(bytearray(), [0]), 0)
        ib = bytearray()
        restarts = []
        for i, (k, h) in enumerate(self.index):
            restarts.append(len(ib))
            _put_varint(ib, 0)
            _put_varint(ib, len(k))
            _put_varint(ib, len(h))
            ib += k
            ib += h
        index = self._write_raw_block(self._finish_block(ib, restarts or [0]), 0)
        footer = bytearray(meta + index)
        footer += b"\0" * (40 - len(footer))
        footer += struct.pack("<Q", MAGIC)
        self.f.write(footer)
        self.offset += 48
        self.f.close()
        self.size = self.offset


def internal_key(user_key, seq, typ=1):
    return user_key + struct.pack("<Q", (seq << 8) | typ)


# ---------------------------------------------------------------- manifest
def _parse_edit(rec, state):
    pos = 0
    while pos < len(rec):
        tag, pos = _get_varint(rec, pos)
        if tag == 1:
            state["comparator"], pos = _get_bytes(rec, pos)
        elif tag in (2, 3, 4, 9):
            v, pos = _get_varint(rec, pos)
            state[{2: "log", 3: "next_file", 4: "last_seq", 9: "prev_log"}[tag]] = v
        elif tag == 5:
            _, pos = _get_varint(rec, pos)
            _, pos = _get_bytes(rec, pos)
        elif tag == 6:
            level, pos = _get_varint(rec, pos)
            num, pos = _get_varint(rec, pos)
            state["files"].pop(num, None)
        elif tag == 7:
            level, pos = _get_varint(rec, pos)
            num, pos = _get_varint(rec, pos)
            size, pos = _get_varint(rec, pos)
            small, pos = _get_bytes(rec, pos)
            large, pos = _get_bytes(rec, pos)
            state["files"][num] = (level, size)
        else:
            raise ValueError(f"unknown manifest tag {tag}")


def read_manifest(db):
    db = Path(db)
    name = (db / "CURRENT").read_text().strip()
    state = {"files": {}, "log": 0, "prev_log": 0}
    for rec in read_log_records(db / name):
        _parse_edit(rec, state)
    return state


def _table_path(db, num):
    for ext in (".ldb", ".sst"):
        p = Path(db) / f"{num:06d}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"table {num} missing in {db}")


def iter_db(db, want=None):
    """Stream (key, seq, value or None for deletions) from every live table and the log.
    Several versions of a key may appear; the highest seq wins. `want(key)` filters early."""
    db = Path(db)
    st = read_manifest(db)
    for num in st["files"]:
        for k, seq, v in read_table(_table_path(db, num)):
            if want is None or want(k):
                yield k, seq, v
    for p in sorted(db.glob("*.log")):
        if int(p.stem) < min(st["log"], st.get("prev_log") or st["log"]):
            continue
        for rec in read_log_records(p):
            for seq, k, v in _parse_batch(rec):
                if want is None or want(k):
                    yield k, seq, v


def read_db(db, want=None):
    """Return {key: value} with the latest value for every live key (optionally filtered).
    Loads the selection into memory - use iter_db or a filter for big worlds."""
    best = {}
    for k, seq, v in iter_db(db, want):
        if k not in best or seq > best[k][0]:
            best[k] = (seq, v)
    return {k: v for k, (s, v) in best.items() if v is not None}


# ---------------------------------------------------------------- incremental append
def max_sequence(db):
    """Highest sequence number used by the database (manifest or any live log)."""
    db = Path(db)
    st = read_manifest(db)
    seq = st.get("last_seq", 0)
    for p in db.glob("*.log"):
        if int(p.stem) < min(st["log"], st.get("prev_log") or st["log"]):
            continue
        for rec in read_log_records(p):
            s, count = struct.unpack_from("<QI", rec, 0)
            seq = max(seq, s + count - 1)
    return seq, st


def append(db, puts, deletes=(), target_file=2 * 1024 * 1024):
    """Add entries to an existing database without rewriting it: new level-0 tables with
    newer sequence numbers + one VersionEdit appended to the MANIFEST. `puts`: {key: value};
    `deletes`: keys to remove (tombstones; harmless if absent). Returns stats."""
    db = Path(db)
    base_seq, st = max_sequence(db)
    # Fold the live log into the new tables and start a fresh log: LevelDB consults the log
    # (memtable) before any table, so stale log entries would otherwise shadow our new data.
    entries = {}
    log_seq = {}
    for p in sorted(db.glob("*.log")):
        if int(p.stem) < min(st["log"], st.get("prev_log") or st["log"]):
            continue
        for rec in read_log_records(p):
            for sq, k, v in _parse_batch(rec):
                if k not in log_seq or sq > log_seq[k]:
                    log_seq[k] = sq
                    entries[k] = v
    for k in deletes:
        entries[k] = None
    entries.update(puts)
    keys = sorted(entries)
    next_file = st.get("next_file", max(list(st["files"]) + [st["log"]]) + 1)
    seq = base_seq
    new_files = []
    tw = None
    num = next_file
    for k in keys:
        if tw is None:
            tw = TableWriter(db / f"{num:06d}.ldb")
        seq += 1
        v = entries[k]
        tw.add(internal_key(k, seq, 0 if v is None else 1), b"" if v is None else v)
        if tw.offset >= target_file:
            tw.finish()
            new_files.append((num, tw.size, tw.smallest, tw.largest))
            num += 1
            tw = None
    if tw is not None:
        tw.finish()
        new_files.append((num, tw.size, tw.smallest, tw.largest))
        num += 1
    for n, *_ in new_files:  # make the tables durable before the manifest points at them
        with open(db / f"{n:06d}.ldb", "rb+") as fh:
            os.fsync(fh.fileno())
    new_log = num
    num += 1
    LogWriter(db / f"{new_log:06d}.log").close()
    edit = bytearray()
    _put_varint(edit, 2)
    _put_varint(edit, new_log)
    _put_varint(edit, 9)
    _put_varint(edit, 0)
    _put_varint(edit, 3)
    _put_varint(edit, num)
    _put_varint(edit, 4)
    _put_varint(edit, seq)
    for n, size, small, large in new_files:
        _put_varint(edit, 7)
        _put_varint(edit, 0)
        _put_varint(edit, n)
        _put_varint(edit, size)
        _put_bytes(edit, small)
        _put_bytes(edit, large)
    name = (db / "CURRENT").read_text().strip()
    mw = LogWriter(db / name, append=True)
    mw.add(bytes(edit))
    mw.close()
    return {"tables": len(new_files), "level": 0, "entries": len(keys), "bytes": sum(f[1] for f in new_files)}


# ---------------------------------------------------------------- full rewrite
class DBRewriter:
    """Collect entries, then write a complete new database.

    put() may be called with any key order; later puts of the same key win.
    Entries of `base_db` are kept unless overwritten, or unless `drop_base(key)`
    returns True (used to remove stale sub-chunks of rewritten chunks).
    """

    TARGET_FILE = 2 * 1024 * 1024

    def __init__(self, db, base_db=None, tmp_dir=None):
        self.db = Path(db)
        self.base_db = Path(base_db) if base_db else None
        self.tmp = Path(tmp_dir or (self.db.parent / (self.db.name + ".tmp")))
        if self.tmp.exists():
            _rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        self.buckets = {}
        self.count = 0
        self.drop_base = lambda key: False

    def _write(self, kind, key, value):
        b = key[0] if key else 0
        f = self.buckets.get((kind, b))
        if f is None:
            f = self.buckets[(kind, b)] = open(self.tmp / f"{kind}{b:03d}", "ab")
        f.write(struct.pack("<II", len(key), len(value)) + key + value)

    def put(self, key, value):
        self._write("n", key, value)
        self.count += 1

    @staticmethod
    def _load(path):
        entries = {}
        if not path.exists():
            return entries
        data = path.read_bytes()
        pos = 0
        while pos < len(data):
            kl, vl = struct.unpack_from("<II", data, pos)
            pos += 8
            k = data[pos:pos + kl]
            pos += kl
            entries[k] = data[pos:pos + vl]
            pos += vl
        path.unlink()
        return entries

    def _write_base(self, key, seq, value):
        b = key[0] if key else 0
        f = self.buckets.get(("b", b))
        if f is None:
            f = self.buckets[("b", b)] = open(self.tmp / f"b{b:03d}", "ab")
        flag = 0 if value is None else 1
        v = value or b""
        f.write(struct.pack("<IIQB", len(key), len(v), seq, flag) + key + v)

    @staticmethod
    def _load_base(path):
        """Latest live value per key from a base bucket (streamed from the old DB)."""
        best = {}
        if not path.exists():
            return {}
        data = path.read_bytes()
        pos = 0
        while pos < len(data):
            kl, vl, seq, flag = struct.unpack_from("<IIQB", data, pos)
            pos += 17
            k = data[pos:pos + kl]
            pos += kl
            v = data[pos:pos + vl] if flag else None
            pos += vl
            if k not in best or seq > best[k][0]:
                best[k] = (seq, v)
        path.unlink()
        return {k: v for k, (s, v) in best.items() if v is not None}

    def finish(self):
        if self.base_db and (self.base_db / "CURRENT").exists():
            # stream the old database: memory stays bounded by one bucket (~1/256 of the DB)
            for k, seq, v in iter_db(self.base_db):
                if not self.drop_base(k):
                    self._write_base(k, seq, v)
        for f in self.buckets.values():
            f.close()
        new_dir = self.db.parent / (self.db.name + ".new")
        if new_dir.exists():
            for p in new_dir.iterdir():
                p.unlink()
        new_dir.mkdir(exist_ok=True)
        files = []  # (num, size, smallest, largest)
        num = 10
        seq = 0
        total = 0
        tw = None
        for b in range(256):
            entries = self._load_base(self.tmp / f"b{b:03d}")
            entries.update(self._load(self.tmp / f"n{b:03d}"))
            for k in sorted(entries):
                if tw is None:
                    tw = TableWriter(new_dir / f"{num:06d}.ldb")
                seq += 1
                tw.add(internal_key(k, seq), entries[k])
                if tw.offset >= self.TARGET_FILE:
                    tw.finish()
                    files.append((num, tw.size, tw.smallest, tw.largest))
                    total += tw.size
                    num += 1
                    tw = None
        if tw is not None:
            tw.finish()
            files.append((num, tw.size, tw.smallest, tw.largest))
            total += tw.size
            num += 1
        # choose a level whose size budget fits everything (10 MB * 10^(L-1))
        level = 1
        while level < 6 and total > 10 * 1024 * 1024 * 10 ** (level - 1) * 0.8:
            level += 1
        log_num = num
        manifest_num = num + 1
        next_file = num + 2
        edit = bytearray()
        _put_varint(edit, 1)
        _put_bytes(edit, b"leveldb.BytewiseComparator")
        _put_varint(edit, 2)
        _put_varint(edit, log_num)
        _put_varint(edit, 9)
        _put_varint(edit, 0)
        _put_varint(edit, 3)
        _put_varint(edit, next_file)
        _put_varint(edit, 4)
        _put_varint(edit, seq)
        for n, size, small, large in files:
            _put_varint(edit, 7)
            _put_varint(edit, level)
            _put_varint(edit, n)
            _put_varint(edit, size)
            _put_bytes(edit, small)
            _put_bytes(edit, large)
        mw = LogWriter(new_dir / f"MANIFEST-{manifest_num:06d}")
        mw.add(bytes(edit))
        mw.close()
        LogWriter(new_dir / f"{log_num:06d}.log").close()
        (new_dir / "CURRENT").write_text(f"MANIFEST-{manifest_num:06d}\n")
        # swap directories
        old = self.db.parent / (self.db.name + ".old")
        if self.db.exists():
            if old.exists():
                _rmtree(old)
            os.replace(self.db, old)
        os.replace(new_dir, self.db)
        if old.exists():
            _rmtree(old)
        try:
            self.tmp.rmdir()
        except OSError:
            pass
        return {"tables": len(files), "level": level, "bytes": total, "entries": seq}


def _rmtree(p):
    """Remove a database folder, with its subfolders (LevelDB / BDS leave "lost" in it)."""
    import shutil
    shutil.rmtree(p)
