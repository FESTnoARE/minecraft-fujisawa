"""Little-endian NBT as used by Bedrock (chunk palettes, level.dat).

Values are plain Python objects wrapped in tag classes only where the type would be
ambiguous: Byte, Short, Int, Long, Float, Double. str -> String, dict -> Compound,
list -> List (element type taken from the first element, or TAG_End if empty),
bytes -> ByteArray.
"""

import struct

import numpy as np

END, BYTE, SHORT, INT, LONG, FLOAT, DOUBLE, BYTE_ARRAY, STRING, LIST, COMPOUND, INT_ARRAY, LONG_ARRAY = range(13)


class _Num:
    __slots__ = ("v",)
    tag = None
    fmt = None

    def __init__(self, v):
        self.v = v

    def __eq__(self, o):
        return type(self) is type(o) and self.v == o.v

    def __hash__(self):
        return hash((type(self), self.v))

    def __repr__(self):
        return f"{type(self).__name__}({self.v!r})"


class Byte(_Num):
    tag, fmt = BYTE, "<b"


class Short(_Num):
    tag, fmt = SHORT, "<h"


class Int(_Num):
    tag, fmt = INT, "<i"


class Long(_Num):
    tag, fmt = LONG, "<q"


class Float(_Num):
    tag, fmt = FLOAT, "<f"


class Double(_Num):
    tag, fmt = DOUBLE, "<d"


class IntArray(list):
    tag = INT_ARRAY


class LongArray(list):
    tag = LONG_ARRAY


_NUM = {BYTE: Byte, SHORT: Short, INT: Int, LONG: Long, FLOAT: Float, DOUBLE: Double}


def _tag_of(v):
    if isinstance(v, _Num):
        return v.tag
    if isinstance(v, bool):
        return BYTE
    if isinstance(v, str):
        return STRING
    if isinstance(v, dict):
        return COMPOUND
    if isinstance(v, (IntArray, LongArray)):
        return v.tag
    if isinstance(v, (list, np.ndarray)):
        return LIST
    if isinstance(v, (bytes, bytearray)):
        return BYTE_ARRAY
    if isinstance(v, int):
        return INT
    if isinstance(v, float):
        return FLOAT
    raise TypeError(f"cannot encode {type(v)}")


def _w_str(out, s):
    b = s.encode("utf-8")
    out += struct.pack("<H", len(b))
    out += b


def _w_payload(out, tag, v):
    if tag in _NUM:
        val = v.v if isinstance(v, _Num) else (1 if v is True else 0 if v is False else v)
        out += struct.pack(_NUM[tag].fmt, val)
    elif tag == STRING:
        _w_str(out, v)
    elif tag == BYTE_ARRAY:
        out += struct.pack("<i", len(v))
        out += bytes(v)
    elif tag == INT_ARRAY:
        out += struct.pack(f"<i{len(v)}i", len(v), *v)
    elif tag == LONG_ARRAY:
        out += struct.pack(f"<i{len(v)}q", len(v), *v)
    elif tag == LIST and isinstance(v, np.ndarray):  # 1-D int array -> list of TAG_Int (fast path)
        out += struct.pack("<bi", INT, len(v))
        out += v.astype("<i4", copy=False).tobytes()
    elif tag == LIST:
        et = _tag_of(v[0]) if v else END
        out += struct.pack("<bi", et, len(v))
        for e in v:
            _w_payload(out, et, e)
    elif tag == COMPOUND:
        for k, e in v.items():
            t = _tag_of(e)
            out += struct.pack("<b", t)
            _w_str(out, k)
            _w_payload(out, t, e)
        out += b"\0"


def dumps(value, name=""):
    """Encode a root compound."""
    out = bytearray()
    out += struct.pack("<b", COMPOUND)
    _w_str(out, name)
    _w_payload(out, COMPOUND, value)
    return bytes(out)


class _Reader:
    def __init__(self, buf, pos=0):
        self.b, self.p = buf, pos

    def take(self, fmt):
        v = struct.unpack_from(fmt, self.b, self.p)
        self.p += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("<H")
        s = bytes(self.b[self.p:self.p + n]).decode("utf-8", "replace")
        self.p += n
        return s

    def payload(self, tag):
        if tag in _NUM:
            return _NUM[tag](self.take(_NUM[tag].fmt))
        if tag == STRING:
            return self.string()
        if tag == BYTE_ARRAY:
            n = self.take("<i")
            v = bytes(self.b[self.p:self.p + n])
            self.p += n
            return v
        if tag == INT_ARRAY:
            n = self.take("<i")
            v = IntArray(struct.unpack_from(f"<{n}i", self.b, self.p))
            self.p += 4 * n
            return v
        if tag == LONG_ARRAY:
            n = self.take("<i")
            v = LongArray(struct.unpack_from(f"<{n}q", self.b, self.p))
            self.p += 8 * n
            return v
        if tag == LIST:
            et, n = self.take("<bi")
            return [self.payload(et) for _ in range(n)]
        if tag == COMPOUND:
            d = {}
            while True:
                t = self.take("<b")
                if t == END:
                    return d
                k = self.string()
                d[k] = self.payload(t)
        raise ValueError(f"bad tag {tag}")


def loads(buf, pos=0):
    """Decode one root tag at `pos`. Returns (name, value, end_pos)."""
    r = _Reader(buf, pos)
    t = r.take("<b")
    name = r.string()
    v = r.payload(t)
    return name, v, r.p


def loads_all(buf):
    """Decode consecutive root compounds (e.g. a block palette)."""
    out, pos = [], 0
    while pos < len(buf):
        _, v, pos = loads(buf, pos)
        out.append(v)
    return out
