"""Map wall near the spawn: the whole map with its place names and the public map's address, on
4 x 4 locked map items in item frames.

- the picture (512 x 512) is drawn from the world's web map (mapview.py)
- the 16 maps are records "map_<id>" in the world's database, written while BDS is stopped
  (before it starts); locked, so the game does not redraw them
- the frames come as a structure (.mcstructure in the map pack) that BDS places with
  "structure load" once it runs: a stone wall 4 x 4 blocks, 6 blocks north of the spawn, the
  frames on its south face
Whenever the picture changes (new map, new passphrase) the maps are written again and the wall is
placed again. Nothing here is checked by BDS itself: how it looks has to be seen in the game.
"""

import hashlib
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import mapview
from ..bedrock import leveldb, nbt
from ..bedrock.world import block_entry
from . import mappack

N = 4  # maps per side
PX = 128 * N
BASE_ID = 7_700_000_000  # map ids of the wall: BASE_ID + version * 100 + k
STRUCT = "regionmap:wall"
FONTS = ["C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/msgothic.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf", "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]


def _font(size):
    for f in FONTS:
        if Path(f).exists():
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
    return None


def picture(world_dir, meta, info=None):
    """512 x 512 RGB picture of the whole map: map, place names, spawn, map address."""
    span = max(meta["x1"] - meta["x0"], meta["z1"] - meta["z0"])
    zm = meta["zmax"]
    z = int(np.clip(zm + math.ceil(math.log2(PX / span)), 0, zm))
    f = 2.0 ** (z - zm)  # pixels per block at zoom z
    w, h = int(math.ceil((meta["x1"] - meta["x0"]) * f)), int(math.ceil((meta["z1"] - meta["z0"]) * f))
    big = Image.new("RGB", (w, h), (110, 140, 95))
    t = meta.get("tile", 256)
    for i in range(int(math.ceil(w / t))):
        for j in range(int(math.ceil(h / t))):
            p = mapview.tile_path(world_dir, z, i, j)
            if p.is_file():
                tile = Image.open(p).convert("RGBA")
                big.paste(tile, (i * t, j * t), tile)
    k = PX / max(w, h)
    small = big.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    img = Image.new("RGB", (PX, PX), (40, 46, 42))
    ox, oy = (PX - small.width) // 2, (PX - small.height) // 2
    img.paste(small, (ox, oy))
    d = ImageDraw.Draw(img)
    s = f * k  # picture pixels per block

    def at(x, zz):
        return ox + (x - meta["x0"]) * s, oy + (zz - meta["z0"]) * s

    if meta.get("spawn"):
        x, y = at(meta["spawn"][0], meta["spawn"][2])
        d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=(230, 40, 40), outline=(255, 255, 255))
    font = _font(11)
    if font is not None:
        taken = []
        for px, pz, name, kind, rank in sorted(meta.get("places") or [], key=lambda p: -p[4]):
            if rank < 2:
                continue
            x, y = at(px, pz)
            box = d.textbbox((x, y), name, font=font, anchor="mm")
            if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in taken):
                continue
            taken.append(box)
            d.text((x, y), name, font=font, anchor="mm", fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        title = _font(14)
        d.text((8, 6), meta.get("name") or "", font=title, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        if info:
            band = f"全体地図 {info['url']}   合言葉 {info['passphrase']}"
            d.rectangle([0, PX - 22, PX, PX], fill=(20, 24, 22))
            d.text((PX // 2, PX - 11), band, font=_font(12), anchor="mm", fill=(255, 235, 120))
    return img


def version(img):
    return int(hashlib.sha256(img.tobytes()).hexdigest()[:6], 16) % 1_000_000


def map_ids(ver):
    return [BASE_ID + ver * 100 + k for k in range(N * N)]


def map_records(img, ver, center):
    """{key: value} of the 16 locked maps (row by row from the north-west)."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    out = {}
    for k, mid in enumerate(map_ids(ver)):
        i, j = k % N, k // N
        part = rgba[j * 128:(j + 1) * 128, i * 128:(i + 1) * 128]
        root = {"mapId": nbt.Long(mid), "parentMapId": nbt.Long(mid), "dimension": nbt.Byte(0),  # -1: BDS warns
                "fullyExplored": nbt.Byte(1), "mapLocked": nbt.Byte(1), "scale": nbt.Byte(0),
                "height": nbt.Short(128), "width": nbt.Short(128), "unlimitedTracking": nbt.Byte(0),
                "xCenter": nbt.Int(int(center[0])), "zCenter": nbt.Int(int(center[2])),
                "colors": part.tobytes(), "decorations": []}
        out[f"map_{mid}".encode()] = nbt.dumps(root)
    return out


def structure(ver):
    """.mcstructure: x = 0..3 west to east, y = 0..3 bottom to top, z = 0 wall, z = 1 frames facing south."""
    sx, sy, sz = N, N, 2
    frame = block_entry("frame", {"facing_direction": nbt.Int(3), "item_frame_map_bit": nbt.Byte(1),
                                  "item_frame_photo_bit": nbt.Byte(0)})
    palette = [block_entry("stone_bricks", {}), frame]
    layer0 = np.zeros(sx * sy * sz, dtype=np.int32)
    layer1 = np.full(sx * sy * sz, -1, dtype=np.int32)
    pos = {}
    ids = map_ids(ver)
    for x in range(sx):
        for y in range(sy):
            idx = (x * sy + y) * sz + 1
            layer0[idx] = 1
            mid = ids[(N - 1 - y) * N + x]  # top row of frames = northern row of the map
            pos[str(idx)] = {"block_entity_data": {
                "id": "ItemFrame", "isMovable": nbt.Byte(1), "x": nbt.Int(x), "y": nbt.Int(y), "z": nbt.Int(1),
                "Item": {"Name": "minecraft:filled_map", "Count": nbt.Byte(1), "Damage": nbt.Short(0),
                         "WasPickedUp": nbt.Byte(0), "tag": {"map_uuid": nbt.Long(mid), "map_is_init": nbt.Byte(1)}},
                "ItemRotation": nbt.Float(0.0), "ItemDropChance": nbt.Float(0.0)}}
    root = {"format_version": nbt.Int(1), "size": [nbt.Int(sx), nbt.Int(sy), nbt.Int(sz)],
            "structure": {"block_indices": [layer0, layer1], "entities": [],
                          "palette": {"default": {"block_palette": palette, "block_position_data": pos}}},
            "structure_world_origin": [nbt.Int(0), nbt.Int(0), nbt.Int(0)]}
    return nbt.dumps(root)


def origin(spawn):
    """Lowest north-west block of the wall: centred on the spawn's x, 6 blocks north, on its ground."""
    x, y, z = spawn
    return x - N // 2, y - 2, z - 6


def prepare(world_dir, info=None, done_version=None):
    """Before BDS starts (the database is not open): picture -> maps in the database + the
    structure in the map pack, unless `done_version` is already this picture's. Returns
    (version, spawn), or None when the world has no web map yet."""
    world_dir = Path(world_dir)
    meta = mapview.load(world_dir)
    if not meta or not meta.get("spawn"):
        return None
    img = picture(world_dir, meta, info)
    ver = version(img)
    if ver == done_version:
        return ver, meta["spawn"]
    leveldb.append(world_dir / "db", map_records(img, ver, meta["spawn"]))
    p = world_dir / "behavior_packs" / mappack.PACK_DIR / "structures" / "regionmap" / "wall.mcstructure"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(structure(ver))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    (world_dir / mapview.MAP_DIR / "wall.png").write_bytes(buf.getvalue())
    return ver, meta["spawn"]


def place_command(spawn):
    x, y, z = origin(spawn)
    return f"structure load {STRUCT} {x} {y} {z}"
