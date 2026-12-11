"""Bedrock world format: chunk records, sub-chunk encoding, level.dat.

Formats (as written/accepted by BDS 1.26.52):
  chunk key      = x:int32le z:int32le [dim:int32le if not overworld] tag:byte [subchunk y:int8]
  0x2C Version   = 42
  0x36 Finalized = int32 2 (done)
  0x40 Blending  = 00 0a
  0x2B Data3D    = 256 x int16 heightmap (index z*16+x? -> we use x + z*16, height above MIN_Y)
                   + 24 biome sections (first: 0x01 + int32 id = single value, rest 0xFF = same as below)
  0x2F SubChunk  = 09, n_storages=1, y:int8, storage(s)
  storage        = (bits<<1)|0, uint32 words (block index = (x*16 + z)*16 + y), int32 n, palette (LE NBT)
"""

import struct

import numpy as np

from . import nbt

BLOCK_VERSION = 18168865  # 1.21.60.33; accepted (and kept) by BDS 1.26.52
CHUNK_VERSION = 42
MIN_Y, MAX_Y = -64, 320

# Block states. Taken from a world BDS 1.26.52 loaded and re-saved without complaint;
# blocks not listed have no states.
_B0, _B1 = nbt.Byte(0), nbt.Byte(1)
STATES = {
    "bedrock": {"infiniburn_bit": _B0},
    "water": {"liquid_depth": nbt.Int(0)},
    "farmland": {"moisturized_amount": nbt.Int(7)},
    "wheat": {"growth": nbt.Int(7)},
    "spruce_log": {"pillar_axis": "y"}, "oak_log": {"pillar_axis": "y"}, "birch_log": {"pillar_axis": "y"},
    "quartz_block": {"pillar_axis": "y"},
    "acacia_log": {"pillar_axis": "y"}, "jungle_log": {"pillar_axis": "y"},
    "acacia_leaves": {"persistent_bit": _B1, "update_bit": _B0},
    "jungle_leaves": {"persistent_bit": _B1, "update_bit": _B0},
    "spruce_leaves": {"persistent_bit": _B1, "update_bit": _B0},
    "oak_leaves": {"persistent_bit": _B1, "update_bit": _B0},
    "birch_leaves": {"persistent_bit": _B1, "update_bit": _B0},
    "andesite_wall": {"wall_connection_type_east": "none", "wall_connection_type_north": "none",
                      "wall_connection_type_south": "none", "wall_connection_type_west": "none",
                      "wall_post_bit": _B1},
    "glass_pane": {"minecraft:connection_east": _B0, "minecraft:connection_north": _B0,
                   "minecraft:connection_south": _B0, "minecraft:connection_west": _B0},
    "iron_bars": {"minecraft:connection_east": _B0, "minecraft:connection_north": _B0,
                  "minecraft:connection_south": _B0, "minecraft:connection_west": _B0},
    "lantern": {"hanging": _B0},
}


# Oriented / stateful variants: palette names "base|variant" (e.g. "dark_oak_stairs|e").
_DIR = {"e": 0, "w": 1, "s": 2, "n": 3}  # stairs: weirdo_direction (side the stair rises towards)
STAIRS = ("dark_oak_stairs", "deepslate_tile_stairs", "stone_brick_stairs", "smooth_quartz_stairs",
          "spruce_stairs", "brick_stairs")
SLABS = ("deepslate_tile_slab", "smooth_stone_slab", "dark_oak_slab")  # verified with BDS (tools/probe_blocks.py)
for _st in STAIRS:
    for _d, _v in _DIR.items():
        STATES[f"{_st}|{_d}"] = {"upside_down_bit": _B0, "weirdo_direction": nbt.Int(_v)}
for _sl in SLABS:
    STATES[f"{_sl}|bottom"] = {"minecraft:vertical_half": "bottom"}
    STATES[f"{_sl}|top"] = {"minecraft:vertical_half": "top"}
STATES.update({
    "dark_oak_log": {"pillar_axis": "y"}, "stripped_dark_oak_log": {"pillar_axis": "y"},
    "smooth_quartz": {"pillar_axis": "y"}, "quartz_pillar": {"pillar_axis": "y"},
})


def block_entry(name, states=None):
    """Palette entry (compound) for a block ("base|variant" names take their states from STATES)."""
    if states is None:
        states = STATES.get(name, {})
    name = name.split("|", 1)[0]
    full = name if ":" in name else "minecraft:" + name
    return {"name": full, "states": states, "version": nbt.Int(BLOCK_VERSION)}


def block_nbt(name, states=None):
    """Encoded palette entry for a block."""
    return nbt.dumps(block_entry(name, states))


def chunk_key(cx, cz, tag, sub=None, dim=0):
    k = struct.pack("<ii", cx, cz)
    if dim:
        k += struct.pack("<i", dim)
    k += bytes([tag])
    if sub is not None:
        k += struct.pack("<b", sub)
    return k


_BITS = (1, 2, 3, 4, 5, 6, 8, 16)


def encode_storage(local, palette_entries):
    """`local`: (16,16,16) [x, y, z] array of indices into palette_entries."""
    n = len(palette_entries)
    bits = next(b for b in _BITS if (1 << b) >= n)
    per = 32 // bits
    flat = np.transpose(local, (0, 2, 1)).reshape(-1).astype(np.uint64)  # x, z, y order
    nw = -(-4096 // per)
    pad = np.zeros(nw * per, dtype=np.uint64)
    pad[:4096] = flat
    shifts = (np.arange(per, dtype=np.uint64) * np.uint64(bits))
    words = (pad.reshape(nw, per) << shifts).sum(axis=1).astype(np.uint32)
    out = bytearray([bits << 1])
    out += words.astype("<u4").tobytes()
    out += struct.pack("<i", n)
    for e in palette_entries:
        out += e
    return bytes(out)


def encode_subchunk(cy, ids, palette_nbt):
    """ids: (16,16,16) [x, y, z] global block ids; palette_nbt: list of encoded entries by id."""
    uniq, inv = np.unique(ids, return_inverse=True)
    local = inv.reshape(ids.shape)
    head = bytes([9, 1]) + struct.pack("<b", cy)
    return head + encode_storage(local, [palette_nbt[i] for i in uniq])


def encode_data3d(heights, biome_id):
    """heights: (16,16) [x, z] = (top solid y + 1) - MIN_Y."""
    hm = np.asarray(heights, dtype="<i2").T.reshape(-1)  # index z*16 + x ... stored [z][x]
    out = bytearray(hm.tobytes())
    out += bytes([1]) + struct.pack("<i", biome_id)
    out += b"\xff" * ((MAX_Y - MIN_Y) // 16 - 1)
    return bytes(out)


def chunk_records(cx, cz, vol, palette_nbt, air_id, biome_id=4):
    """Yield (key, value) for one chunk. vol: (16, H, 16) [x, y, z] global ids from MIN_Y."""
    yield chunk_key(cx, cz, 0x2C), bytes([CHUNK_VERSION])
    H = vol.shape[1]
    nonair = vol != air_id
    any_y = nonair.any(axis=(0, 2))
    # Heightmap left at 0 like the worlds BDS already accepted; BDS/clients recompute it.
    yield chunk_key(cx, cz, 0x2B), encode_data3d(np.zeros((16, 16), dtype=np.int16), biome_id)
    for cy in range(MIN_Y // 16, MAX_Y // 16):
        y0 = cy * 16 - MIN_Y
        if not any_y[y0:y0 + 16].any():
            continue
        yield chunk_key(cx, cz, 0x2F, cy), encode_subchunk(cy, vol[:, y0:y0 + 16, :], palette_nbt)
    yield chunk_key(cx, cz, 0x36), struct.pack("<i", 2)
    yield chunk_key(cx, cz, 0x40), b"\x00\x0a"


def is_chunk_key(k):
    return len(k) in (9, 10, 13, 14)


def chunk_prefix(k):
    """(x, z, dim) of a chunk key, or None."""
    if len(k) in (9, 10):
        x, z = struct.unpack_from("<ii", k)
        return x, z, 0
    if len(k) in (13, 14):
        return struct.unpack_from("<iii", k)
    return None


# ---------------------------------------------------------------- level.dat
def read_level_dat(path):
    data = open(path, "rb").read()
    version, length = struct.unpack_from("<ii", data)
    _, root, _ = nbt.loads(data, 8)
    return version, root


def write_level_dat(path, version, root):
    body = nbt.dumps(root)
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", version, len(body)) + body)


def decode_subchunk(data):
    """Inverse of encode_subchunk: returns (cy, ids[x, y, z] local, palette list of dicts)."""
    ver, n = data[0], data[1]
    pos = 2
    cy = struct.unpack_from("<b", data, pos)[0] if ver >= 9 else None
    pos += 1 if ver >= 9 else 0
    bits = data[pos] >> 1
    pos += 1
    per = 32 // bits if bits else 0
    nw = -(-4096 // per) if bits else 0
    words = np.frombuffer(data, dtype="<u4", count=nw, offset=pos).astype(np.uint64)
    pos += 4 * nw
    count = struct.unpack_from("<i", data, pos)[0]
    pos += 4
    pal = []
    for _ in range(count):
        _, v, pos = nbt.loads(data, pos)
        pal.append(v)
    if bits:
        shifts = np.arange(per, dtype=np.uint64) * np.uint64(bits)
        idx = ((words[:, None] >> shifts) & np.uint64((1 << bits) - 1)).reshape(-1)[:4096]
    else:
        idx = np.zeros(4096, dtype=np.uint64)
    ids = idx.reshape(16, 16, 16).transpose(0, 2, 1)  # stored x, z, y -> [x, y, z]
    return cy, ids.astype(np.int32), pal
