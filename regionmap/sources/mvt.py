"""Minimal Mapbox Vector Tile (protobuf) decoder - pure Python, read-only."""

import struct


def _varint(b, p):
    r = s = 0
    while True:
        c = b[p]
        p += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, p
        s += 7


def _fields(b):
    """Yield (field number, wire type, value) of a protobuf message."""
    p = 0
    n = len(b)
    while p < n:
        key, p = _varint(b, p)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, p = _varint(b, p)
        elif wt == 1:
            v = b[p:p + 8]
            p += 8
        elif wt == 2:
            ln, p = _varint(b, p)
            v = b[p:p + ln]
            p += ln
        elif wt == 5:
            v = b[p:p + 4]
            p += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield f, wt, v


def _packed(b):
    out, p = [], 0
    while p < len(b):
        v, p = _varint(b, p)
        out.append(v)
    return out


def _zz(n):
    return (n >> 1) ^ -(n & 1)


def _value(b):
    for f, wt, v in _fields(b):
        if f == 1:
            return bytes(v).decode("utf-8", "replace")
        if f == 2:
            return struct.unpack("<f", v)[0]
        if f == 3:
            return struct.unpack("<d", v)[0]
        if f in (4, 5):
            return v
        if f == 6:
            return _zz(v)
        if f == 7:
            return bool(v)
    return None


def _geometry(cmds):
    """Decode a geometry command stream into a list of parts (lists of (x, y))."""
    parts, cur = [], []
    x = y = 0
    i = 0
    while i < len(cmds):
        cmd, count = cmds[i] & 7, cmds[i] >> 3
        i += 1
        if cmd == 1:  # MoveTo
            for _ in range(count):
                x += _zz(cmds[i])
                y += _zz(cmds[i + 1])
                i += 2
                if cur:
                    parts.append(cur)
                cur = [(x, y)]
        elif cmd == 2:  # LineTo
            for _ in range(count):
                x += _zz(cmds[i])
                y += _zz(cmds[i + 1])
                i += 2
                cur.append((x, y))
        elif cmd == 7:  # ClosePath
            if cur:
                cur.append(cur[0])
                parts.append(cur)
                cur = []
    if cur:
        parts.append(cur)
    return parts


def ring_area(r):
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(r, r[1:])) / 2.0


def decode(data, layers=None):
    """{layer name: {"extent": int, "features": [{"type", "props", "parts"}]}}"""
    out = {}
    for f, wt, v in _fields(data):
        if f != 3:
            continue
        name, extent, keys, vals, feats = None, 4096, [], [], []
        for lf, lwt, lv in _fields(v):
            if lf == 1:
                name = bytes(lv).decode()
            elif lf == 5:
                extent = lv
            elif lf == 3:
                keys.append(bytes(lv).decode())
            elif lf == 4:
                vals.append(_value(lv))
            elif lf == 2:
                feats.append(lv)
        if layers and name not in layers:
            continue
        lst = []
        for fb in feats:
            tags, gtype, geom = [], 0, []
            for ff, fwt, fv in _fields(fb):
                if ff == 2:
                    tags = _packed(fv)
                elif ff == 3:
                    gtype = fv
                elif ff == 4:
                    geom = _packed(fv)
            props = {keys[tags[i]]: vals[tags[i + 1]] for i in range(0, len(tags) - 1, 2)}
            lst.append({"type": gtype, "props": props, "parts": _geometry(geom)})
        out[name] = {"extent": extent, "features": lst}
    return out
