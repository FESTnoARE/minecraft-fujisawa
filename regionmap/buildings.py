"""Buildings and structures: style choice (plan) and voxel rendering (render / render_structures).

Styles (share set in params buildings.styles where several fit a building):

  house_jp      和風住宅: plaster or wood walls, dark timber corners, tiled hip / gable roof with eaves
  house_modern  現代住宅: concrete / panel walls, wide windows, flat or mono-pitch roof
  apartment     マンション: regular windows, balconies on the long side, flat roof with parapet
  office        オフィス: glass curtain wall with floor bands, setbacks when tall, roof plant room
  shop          店舗: glass shop front with an awning, flats above
  factory       工場・倉庫: metal walls, a row of high windows, flat roof with vents
  public        学校・病院・役所: banded windows, flat roof
  temple        寺社: timber walls with red pillars, big tiled roof with deep eaves
  greenhouse    温室: glass

OSM details used: building / building:part, building:levels, height, min_height,
building:min_level, roof:shape, roof:height, building:colour, roof:colour, amenity, shop.
Outlines that are drawn by their parts are skipped (Simple 3D Buildings).
"""

import math

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .blocks import AIR, COLORS, ID
from .osm import _num, stable_hash
from .region import MAX_Y, MIN_Y

STYLES = ("house_jp", "house_modern", "apartment", "office", "shop", "factory", "public", "temple", "greenhouse",
          "tower_part")

# roof families: (stairs, full block, slab or None)
ROOF = {"deepslate_tile": ("deepslate_tile_stairs", "deepslate_tiles", "deepslate_tile_slab"),
        "dark_oak": ("dark_oak_stairs", "dark_oak_planks", "dark_oak_slab"),
        "stone_brick": ("stone_brick_stairs", "stone_bricks", None),
        "brick": ("brick_stairs", "brick_block", None),
        "spruce": ("spruce_stairs", "spruce_planks", None),
        "quartz": ("smooth_quartz_stairs", "smooth_quartz", None)}

MAT = {
    "house_jp": {"wall": ["white_terracotta", "calcite", "birch_planks", "spruce_planks", "light_gray_terracotta",
                          "white_concrete"],
                 "trim": ["dark_oak_log", "stripped_dark_oak_log", "spruce_planks"],
                 "roof": ["deepslate_tile", "deepslate_tile", "dark_oak", "stone_brick", "brick"]},
    "house_modern": {"wall": ["white_concrete", "light_gray_concrete", "smooth_quartz", "tuff_bricks", "calcite",
                              "gray_concrete", "birch_planks"],
                     "trim": ["gray_concrete", "black_concrete", "dark_oak_planks", "white_concrete"],
                     "roof": ["dark_oak", "deepslate_tile", "quartz"], "flat": ["light_gray_concrete", "gray_concrete", "smooth_stone"]},
    "apartment": {"wall": ["white_concrete", "smooth_quartz", "light_gray_concrete", "brick_block", "calcite",
                           "white_terracotta", "smooth_sandstone"],
                  "trim": ["light_gray_concrete", "gray_concrete", "stone_bricks", "white_concrete"],
                  "flat": ["light_gray_concrete", "smooth_stone", "gray_concrete"]},
    "office": {"wall": ["light_blue_stained_glass", "gray_stained_glass", "cyan_stained_glass", "black_stained_glass",
                        "glass", "white_stained_glass"],
               "trim": ["light_gray_concrete", "gray_concrete", "white_concrete", "polished_andesite", "black_concrete",
                        "smooth_quartz"],
               "flat": ["light_gray_concrete", "gray_concrete", "smooth_stone"]},
    "shop": {"wall": ["white_concrete", "light_gray_concrete", "brick_block", "smooth_sandstone", "white_terracotta",
                      "calcite"],
             "trim": ["red_concrete", "blue_concrete", "orange_concrete", "yellow_concrete", "gray_concrete",
                      "black_concrete"],
             "flat": ["light_gray_concrete", "gray_concrete"]},
    "factory": {"wall": ["light_gray_concrete", "iron_block", "smooth_stone", "white_concrete", "weathered_cut_copper",
                         "polished_andesite"],
                "trim": ["gray_concrete", "blue_concrete", "light_gray_concrete"],
                "flat": ["gray_concrete", "light_gray_concrete", "iron_block"]},
    "public": {"wall": ["white_concrete", "calcite", "light_gray_concrete", "smooth_sandstone", "white_terracotta"],
               "trim": ["gray_concrete", "stone_bricks", "light_gray_concrete"],
               "flat": ["light_gray_concrete", "gray_concrete"]},
    "temple": {"wall": ["dark_oak_planks", "white_terracotta", "stripped_dark_oak_log"],
               "trim": ["red_terracotta", "dark_oak_log", "red_concrete"], "roof": ["deepslate_tile", "dark_oak"]},
    "greenhouse": {"wall": ["glass"], "trim": ["iron_bars"], "flat": ["glass"]},
    # pieces of towers mapped with building:part (Skytree ...): plain, no windows or balconies
    "tower_part": {"wall": ["white_concrete", "smooth_quartz", "light_gray_concrete"],
                   "trim": ["light_gray_concrete", "white_concrete"], "flat": ["white_concrete", "light_gray_concrete"]},
}

HOUSE = {"house", "detached", "semidetached_house", "terrace", "bungalow", "farm", "residential", "cabin", "hut",
         "static_caravan", "shed", "garage", "garages", "carport", "farm_auxiliary", "barn", "stable"}
COMMERCIAL = {"commercial", "retail", "supermarket", "kiosk", "shop", "mall", "department_store"}
OFFICE = {"office", "government", "bank", "hotel", "skyscraper", "tower"}
INDUSTRIAL = {"industrial", "warehouse", "factory", "manufacture", "hangar", "storage_tank", "service", "transportation"}
PUBLIC = {"school", "hospital", "university", "college", "public", "civic", "kindergarten", "train_station",
          "fire_station", "sports_hall", "townhall", "museum", "library", "stadium"}
RELIGIOUS = {"temple", "shrine", "church", "cathedral", "chapel", "mosque", "religious", "monastery"}

ROOF_SHAPES = {"flat": "flat", "gabled": "gable", "hipped": "hip", "half-hipped": "hip", "side_hipped": "hip",
               "pyramidal": "pyramid", "dome": "dome", "onion": "dome", "round": "dome", "skillion": "skillion",
               "mansard": "hip", "gambrel": "gable", "saltbox": "gable", "cone": "pyramid"}

COLOUR_NAMES = {"white": (235, 235, 235), "grey": (150, 150, 150), "gray": (150, 150, 150), "silver": (190, 190, 190),
                "black": (30, 30, 30), "red": (160, 40, 40), "brown": (110, 75, 50), "beige": (215, 200, 160),
                "yellow": (230, 200, 60), "blue": (50, 80, 170), "green": (60, 120, 60), "orange": (220, 120, 30),
                "tan": (200, 170, 120), "maroon": (110, 30, 30), "cream": (240, 230, 200), "pink": (220, 150, 160)}


# ---------------------------------------------------------------- plan
def _levels(t, key):
    try:
        return float(str(t.get(key, "")).split(";")[0])
    except ValueError:
        return None


def _colour(txt, candidates):
    """Nearest block (by preview colour) to an OSM colour name or #rrggbb."""
    if not txt:
        return None
    txt = txt.strip().lower()
    rgb = None
    if txt.startswith("#") and len(txt) in (4, 7):
        h = txt[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        try:
            rgb = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            return None
    else:
        rgb = COLOUR_NAMES.get(txt)
    if rgb is None:
        return None
    best = min(candidates, key=lambda n: sum((a - b) ** 2 for a, b in zip(COLORS[ID[_block(n)]], rgb)))
    return best


def _block(name):
    """Palette block for a material name (roof families map to their full block)."""
    return ROOF[name][1] if name in ROOF else name


def _pick(options, h):
    return options[h % len(options)]


def choose_style(b, kind, area_m2, levels, weights, h, dense):
    t = b.tags
    if kind == "greenhouse":
        return "greenhouse"
    if kind in RELIGIOUS or t.get("amenity") == "place_of_worship":
        return "temple"
    if kind in INDUSTRIAL:
        return "factory"
    if kind in PUBLIC or t.get("amenity") in ("school", "hospital", "townhall", "library", "university"):
        return "public"
    if kind in COMMERCIAL or "shop" in t:
        cands = ["office"] if levels >= 8 else (["shop", "office"] if levels >= 3 else ["shop"])
    elif kind in OFFICE:
        cands = ["office"]
    elif kind in ("apartments", "dormitory") or (kind == "residential" and levels >= 3):
        cands = ["apartment"]
    elif kind in HOUSE or (area_m2 < 250 and levels <= 3):
        cands = ["house_jp", "house_modern"]
    elif levels >= 6:
        cands = ["office", "apartment"]
    elif levels >= 3:
        cands = ["apartment", "office", "shop"] if dense else ["apartment", "office"]
    elif area_m2 > 1500:
        cands = ["factory"]
    else:
        cands = ["house_jp", "house_modern"]
    w = np.array([max(0.0, float(weights.get(c, 1.0))) for c in cands])
    if w.sum() <= 0:
        w = np.ones(len(cands))
    u = (h % 10007) / 10007.0 * w.sum()
    return cands[int(np.searchsorted(np.cumsum(w), u, side="right").clip(0, len(cands) - 1))]


def plan(f, region, params, ground_y_at):
    """Heights, styles and materials of all buildings; heights of structures."""
    bp = params["buildings"]
    vscale = region.vertical.m_per_block
    fh_m = bp["floor_height_m"]
    weights = bp.get("styles", {})
    # outlines drawn by their parts (Simple 3D Buildings): skip the outline
    parts = [b for b in f.buildings if b.part]
    if parts:
        ptree = shapely.STRtree([b.poly for b in parts])
        keep = []
        for b in f.buildings:
            # an outline is a whole building on the ground (a piece with min_height is not one)
            if not b.part and "min_height" not in b.tags and "building:min_level" not in b.tags:
                idx = ptree.query(b.poly)
                cov = sum(parts[i].poly.intersection(b.poly).area for i in idx) if len(idx) else 0.0
                if cov >= 0.3 * b.poly.area:
                    continue
            keep.append(b)
        f.buildings = keep
    _clear_roads(f)
    polys = [b.poly for b in f.buildings]
    tree = shapely.STRtree(polys) if polys else None
    areas = np.array([p.area for p in polys]) if polys else np.zeros(0)
    for b in f.buildings:
        p = b.poly
        pts = np.array(p.exterior.coords)[:-1]
        c = p.representative_point()
        gy = ground_y_at(np.append(pts[:, 0], c.x), np.append(pts[:, 1], c.y))
        b.base_y = int(round(float(np.nanmedian(gy))))
        t = b.tags
        ls = float(region.local_scale(c.x, c.y))
        area_m2 = p.area * ls * ls
        kind = t.get("building", t.get("building:part", "yes"))
        if kind in ("yes", "part", "base", "roof") and "building:part" in t:
            kind = "yes"
        levels = _levels(t, "building:levels")
        height_m = _num(t["height"], 1, 1000) if "height" in t else None
        min_m = _num(t["min_height"], 0, 1000) if "min_height" in t else None
        min_lv = _levels(t, "building:min_level")
        if min_m is None and min_lv:
            min_m = min_lv * fh_m
        # how built-up the surroundings are (share of the ground covered by buildings within ~60 m)
        r = 60.0 / ls
        dens = 0.0
        if tree is not None:
            circle = c.buffer(r, quad_segs=4)
            idx = tree.query(circle)
            dens = float(areas[idx].sum()) / max(circle.area, 1e-9) if len(idx) else 0.0
        mode = bp.get("infer_levels", "auto")
        dense = mode == "urban" or (mode == "auto" and dens > 0.35)
        if levels is None and height_m is None:
            if kind in ("roof", "greenhouse", "garage", "garages", "shed", "farm_auxiliary", "hut", "carport"):
                levels = 1
            elif kind in ("school", "apartments", "hospital", "public", "civic", "office", "hotel"):
                levels = 3 if not dense else 5
            elif area_m2 < bp["small_area_m2"]:
                levels = 1
            elif dense:  # city blocks: bigger footprints stand taller
                levels = int(np.clip(round(2 + area_m2 / 180.0 * min(1.0, dens * 1.6)), 2, 14))
            else:
                levels = bp["default_levels"]
        if levels is None:
            levels = max(1, round(height_m / fh_m))
        b.levels = int(max(1, round(levels)))
        if height_m is None:
            height_m = levels * fh_m
        h = stable_hash("b", b.osm_id)
        b.style = choose_style(b, kind, area_m2, b.levels, weights, h, dense)
        m = MAT[b.style]
        b.wall = _colour(t.get("building:colour"), m["wall"]) or _pick(m["wall"], h)
        b.trim = _pick(m["trim"], h >> 5)
        shape = ROOF_SHAPES.get(t.get("roof:shape", ""), "")
        if not shape:
            if b.style in ("house_jp", "temple"):
                shape = bp["roof_shape"] if bp["roof_shape"] in ("hip", "gable") else "hip"
                if bp["roof_shape"] == "flat":
                    shape = "flat"
            elif b.style == "house_modern":
                shape = "skillion" if (h >> 9) & 1 else "flat"
            else:
                shape = "flat"
        if area_m2 > bp["flat_roof_area_m2"] and shape in ("hip", "gable") and b.style != "temple":
            shape = "flat"
        b.roof_shape = shape
        b.flat_roof = shape == "flat"
        if shape == "flat":
            b.roof = _colour(t.get("roof:colour"), m.get("flat", ["light_gray_concrete"])) or _pick(m.get("flat", ["light_gray_concrete"]), h >> 11)
        else:
            fams = m.get("roof", ["deepslate_tile"])
            b.roof = _colour(t.get("roof:colour"), fams) or _pick(fams, h >> 11)
        rh = _num(t["roof:height"], 0, 100) if "roof:height" in t else None
        b.roof_h = int(round(rh / vscale)) if rh else 0
        if b.style == "greenhouse":
            b.wall, b.roof = "glass", "glass"
        b.min_y = int(round((min_m or 0.0) / vscale))
        b.height = int(max(b.min_y + 2, int(round(height_m / vscale))))
    _structures(f, region, ground_y_at, parts)
    _fit_tall(f)


MIN_KEEP = 0.4  # a building that is mostly road (misplaced footprint) is dropped


def _clear_roads(f):
    """Roads win over buildings: cut the road (with its full width and a block to spare) out of
    every footprint standing on the ground. Paths (priority 1) may run through buildings."""
    roads = [r for r in f.roads if not r.tunnel and not r.bridge and r.priority >= 2]
    if not roads or not f.buildings:
        return
    shapes = [r.line.buffer(r.width / 2 + 1.0, cap_style="flat") for r in roads]
    rtree = shapely.STRtree(shapes)
    keep = []
    for b in f.buildings:
        if b.min_y > 0 or "min_height" in b.tags or "building:min_level" in b.tags:  # raised pieces (bridges between towers ...) may span roads
            keep.append(b)
            continue
        idx = rtree.query(b.poly)
        if len(idx):
            cut = b.poly.difference(shapely.union_all([shapes[i] for i in idx]))
            if cut.is_empty or cut.area < MIN_KEEP * b.poly.area:
                continue
            if cut.geom_type == "MultiPolygon":  # keep the biggest piece (slivers across the road go)
                cut = max(cut.geoms, key=lambda g: g.area)
            b.poly = cut
        keep.append(b)
    f.buildings = keep


def _fit_tall(f):
    """Keep every building inside the world. Pieces of one building (touching parts) shrink
    together by the same factor, so a tall tower keeps its proportions."""
    bl = f.buildings
    if not bl:
        return
    tree = shapely.STRtree([b.poly for b in bl])
    parent = list(range(len(bl)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    over = [i for i, b in enumerate(bl) if b.base_y + b.height > MAX_Y - 12]
    for i in over:
        for j in tree.query(bl[i].poly.buffer(0.5)):
            if bl[j].part or bl[i].part:
                parent[find(int(j))] = find(i)
    groups = {}
    for i in range(len(bl)):
        groups.setdefault(find(i), []).append(i)
    for members in groups.values():
        top = max(bl[i].base_y + bl[i].height for i in members)
        if top <= MAX_Y - 12:
            continue
        base = min(bl[i].base_y for i in members)
        k = (MAX_Y - 12 - base) / max(1, top - base)
        for i in members:
            b = bl[i]
            b.height = max(2, int(b.height * k))
            b.min_y = int(b.min_y * k)


def _structures(f, region, ground_y_at, parts):
    """Base and height of structures. Towers are often mapped as a stack of pieces too (building
    parts, or buildings with min_height: decks, antenna): a tower is drawn from its template, at
    the height of its tallest piece, and the pieces inside its footprint are dropped. Other
    structures mapped with pieces (chimneys ...) are left to the pieces."""
    vscale = region.vertical.m_per_block
    pieces = [b for b in f.buildings if b.part or b.min_y > 0]
    ptree = shapely.STRtree([b.poly for b in pieces]) if pieces else None
    drop, keep = set(), []
    for s in getattr(f, "structures", []):
        s.base_y = int(round(float(ground_y_at(np.array([s.x]), np.array([s.z]))[0])))
        near = []
        if ptree is not None:
            reach = max(5.0, s.radius * 1.2)
            near = [pieces[int(i)] for i in ptree.query(shapely.Point(s.x, s.z).buffer(reach))
                    if pieces[int(i)].poly.representative_point().distance(shapely.Point(s.x, s.z)) <= reach]
        if near:
            top_m = max(b.height for b in near) * vscale  # their heights are already in blocks
            if s.kind == "tower":
                s.height_m = max(s.height_m, top_m)
                drop |= {id(b) for b in near}
            else:
                continue  # the pieces draw it
        h = int(round(s.height_m / vscale))
        room = MAX_Y - 6 - s.base_y
        s.height = max(4, min(h, room))  # very tall (Skytree at 1 m per block): shrink to fit the world
        keep.append(s)
    f.structures = keep
    if drop:
        f.buildings = [b for b in f.buildings if id(b) not in drop]


# ---------------------------------------------------------------- rendering helpers
class _Put:
    """Writes into the tile volume from building-local coordinates (crop of the tile window)."""

    def __init__(self, vol, ox, oz):
        self.vol, self.ox, self.oz = vol, ox, oz  # local (0, 0) -> vol index (ox, oz)
        self.T = vol.shape[0]
        self.H = vol.shape[1]

    def __call__(self, xs, y, zs, block, only_air=False):
        xs = np.asarray(xs) + self.ox
        zs = np.asarray(zs) + self.oz
        ys = np.broadcast_to(np.asarray(y) - MIN_Y, xs.shape)
        ok = (xs >= 0) & (xs < self.T) & (zs >= 0) & (zs < self.T) & (ys >= 1) & (ys < self.H)
        if not ok.any():
            return
        xs, ys, zs = xs[ok], ys[ok], zs[ok]
        blk = np.broadcast_to(np.asarray(block), ok.shape)[ok] if np.ndim(block) else block
        if only_air:
            free = self.vol[xs, ys, zs] == AIR
            xs, ys, zs = xs[free], ys[free], zs[free]
            blk = blk[free] if np.ndim(blk) else blk
        self.vol[xs, ys, zs] = blk


def _raster(poly, x0, z0, w, h):
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    polys = poly.geoms if hasattr(poly, "geoms") else [poly]
    for p in polys:
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        d.polygon([(x - x0 - 0.5, z - z0 - 0.5) for x, z in p.exterior.coords], fill=1)
        for ring in p.interiors:
            d.polygon([(x - x0 - 0.5, z - z0 - 0.5) for x, z in ring.coords], fill=0)
    return np.asarray(img).T.astype(bool)


def _dist(m):
    return ndi.distance_transform_cdt(np.pad(m, 1), metric="chessboard")[1:-1, 1:-1]


def _sides(m):
    """Outward normals of edge pixels: dict dir -> mask of edge pixels whose neighbour that way is outside."""
    p = np.pad(m, 1)
    c = p[1:-1, 1:-1]
    return {"e": c & ~p[2:, 1:-1], "w": c & ~p[:-2, 1:-1], "s": c & ~p[1:-1, 2:], "n": c & ~p[1:-1, :-2]}


_STEP = {"e": (1, 0), "w": (-1, 0), "s": (0, 1), "n": (0, -1)}
_OPP = {"e": "w", "w": "e", "s": "n", "n": "s"}


def _roof_levels(m, dist, shape, cap):
    """Roof height (blocks above the wall top) per pixel of the footprint."""
    if shape in ("hip", "pyramid"):
        return np.minimum(dist - 1, cap) * m
    if shape == "gable":
        return np.minimum(_gable(m), cap) * m
    if shape == "skillion":
        xs, zs = np.nonzero(m)
        span_x, span_z = xs.max() - xs.min(), zs.max() - zs.min()
        if span_x >= span_z:  # slope across the short (z) side
            lv = (zs.max() - np.arange(m.shape[1]))[None, :] * np.ones((m.shape[0], 1))
        else:
            lv = (xs.max() - np.arange(m.shape[0]))[:, None] * np.ones((1, m.shape[1]))
        lv = np.clip(lv * 0.5, 0, cap)
        return np.floor(lv).astype(np.int64) * m
    if shape == "dome":
        xs, zs = np.nonzero(m)
        cx, cz = xs.mean(), zs.mean()
        X, Z = np.meshgrid(np.arange(m.shape[0]), np.arange(m.shape[1]), indexing="ij")
        R = max(1.0, float(dist.max()))
        rr = np.hypot(X - cx, Z - cz)
        return (np.sqrt(np.clip(R * R - rr * rr, 0, None)) * m).astype(np.int64)
    return np.zeros(m.shape, dtype=np.int64)


def _gable(m):
    xs, zs = np.nonzero(m)
    axis = 1 if (xs.max() - xs.min()) >= (zs.max() - zs.min()) else 0  # ridge along the long side
    mm = m.astype(np.int64)
    fwd = np.zeros_like(mm)
    bwd = np.zeros_like(mm)
    n = mm.shape[axis]
    prev = np.zeros(mm.shape[1 - axis], dtype=np.int64)
    sl = [slice(None)] * 2
    for i in range(n):
        sl[axis] = i
        prev = (prev + 1) * mm[tuple(sl)]
        fwd[tuple(sl)] = prev
    prev = np.zeros(mm.shape[1 - axis], dtype=np.int64)
    for i in range(n - 1, -1, -1):
        sl[axis] = i
        prev = (prev + 1) * mm[tuple(sl)]
        bwd[tuple(sl)] = prev
    return np.maximum(np.minimum(fwd, bwd) - 1, 0)


def _uphill(lv, m):
    """Direction (e/w/s/n) towards the highest neighbour of each pixel, '' at ridges / flats."""
    p = np.pad(np.where(m, lv, -1), 1, constant_values=-1)
    c = p[1:-1, 1:-1]
    nb = {"e": p[2:, 1:-1], "w": p[:-2, 1:-1], "s": p[1:-1, 2:], "n": p[1:-1, :-2]}
    best = np.full(lv.shape, "", dtype=object)
    bestv = c.copy()
    for d, v in nb.items():
        up = v > bestv
        best = np.where(up, d, best)
        bestv = np.where(up, v, bestv)
    return best


# ---------------------------------------------------------------- buildings
def render(vol, buildings, tx0, tz0, wx0, wz0, W, M, others, params, vscale, roads=None):
    """Draw buildings into the tile volume. `others`: (W, W) bool of all building footprints in
    the window (eaves and balconies stay off neighbours); `roads`: (W, W) mask of road surface
    that buildings standing on the ground must leave free."""
    bp = params["buildings"]
    fh = max(2, int(round(bp["floor_height_m"] / vscale)))
    for b in buildings:
        _render_one(vol, b, tx0, tz0, wx0, wz0, W, M, others, bp, fh, roads)


def _crop(mask, wi0, wk0, w, h, W):
    out = np.zeros((w, h), dtype=bool)
    a0, a1 = max(0, wi0), min(W, wi0 + w)
    c0, c1 = max(0, wk0), min(W, wk0 + h)
    if a1 > a0 and c1 > c0:
        out[a0 - wi0:a1 - wi0, c0 - wk0:c1 - wk0] = mask[a0:a1, c0:c1]
    return out


def _render_one(vol, b, tx0, tz0, wx0, wz0, W, M, others, bp, fh, roads=None):
    x0, z0, x1, z1 = b.poly.bounds
    pad = 3
    ix0, iz0 = int(math.floor(x0)) - pad, int(math.floor(z0)) - pad
    ix1, iz1 = int(math.ceil(x1)) + pad, int(math.ceil(z1)) + pad
    # only if it can reach the tile core
    if ix1 < tx0 or iz1 < tz0 or ix0 >= tx0 + vol.shape[0] or iz0 >= tz0 + vol.shape[0]:
        return
    w, h = ix1 - ix0, iz1 - iz0
    if w <= 0 or h <= 0 or w * h > 4_000_000:
        return
    m = _raster(b.poly, ix0, iz0, w, h)
    wi0, wk0 = ix0 - wx0, iz0 - wz0
    road = _crop(roads, wi0, wk0, w, h, W) if roads is not None else np.zeros_like(m)
    if b.min_y == 0:
        m &= ~road  # the road stays open (footprints were cut in plan; this catches raster slivers)
    if not m.any():
        return
    put = _Put(vol, ix0 - tx0, iz0 - tz0)
    # neighbours' footprints in the crop (from the window mask, outside the window: assume free)
    occ = _crop(others, wi0, wk0, w, h, W) & ~m
    gx = ix0 + np.arange(w)[:, None]  # world coords for patterns
    gz = iz0 + np.arange(h)[None, :]
    hsh = stable_hash("b", b.osm_id)
    style = b.style or "house_modern"
    base = b.base_y + b.min_y
    top = b.base_y + max(b.height, b.min_y + 2)
    H = top - base
    wall, trim = ID[_block(b.wall)], ID[_block(b.trim or b.wall)]
    glass = ID["glass_pane"] if style in ("house_jp", "apartment", "public", "shop", "house_modern") else ID[_block(b.wall)]
    if style == "house_modern":
        glass = ID["glass"]
    floor_blk = ID["smooth_stone"] if style in ("office", "apartment", "public", "factory", "shop") else ID["oak_planks"]

    # setbacks of tall office towers: the upper part steps in
    masks = [(1, m)]
    if style == "office" and H >= 40:
        m2 = ndi.binary_erosion(m, iterations=1)
        m3 = ndi.binary_erosion(m, iterations=2)
        if m2.sum() > 9:
            masks.append((int(H * 0.72), m2))
        if m3.sum() > 9:
            masks.append((int(H * 0.88), m3))
    level_of = np.zeros(H + 1, dtype=np.int64)
    for k, (y_from, _) in enumerate(masks):
        level_of[y_from:] = k
    cur = None
    for y in range(1, H + 1):
        mk = masks[level_of[y]][1]
        if cur is not mk:
            cur = mk
            dist = _dist(mk)
            edge = mk & (dist == 1)
            sides = _sides(mk)
            along_x = sides["n"] | sides["s"]  # walls facing north/south run along x
            u = np.broadcast_to(np.where(along_x, gx, gz), mk.shape)  # position along the wall
            corner = edge & ((sides["e"] | sides["w"]) & (sides["n"] | sides["s"]))
            inner = mk & ~edge
            ex, ez = np.nonzero(edge)
            ix, iz = np.nonzero(inner)
            if y > 1:  # setback: the ledge left outside the narrower upper part gets a roof
                lx, lz = np.nonzero(masks[0][1] & ~mk)
                put(lx, base + y - 1, lz, ID[_block(b.roof)] if not b.roof in ROOF else ID["light_gray_concrete"])
        fi, yy = (y - 1) // fh, (y - 1) % fh
        uu = u[ex, ez]
        cor = corner[ex, ez]
        blk = np.full(ex.shape, wall, dtype=np.uint16)
        if style == "house_jp":
            blk[cor] = trim
            win = (yy == 1) & (uu % 3 == 1) & ~cor
            blk[win] = glass
            if yy == fh - 1 and y < H:
                blk[~cor] = trim if trim != wall else wall  # timber band under each floor
        elif style == "house_modern":
            win = (yy <= 1) & (uu % 5 >= 2) & ~cor
            blk[win] = glass
            if yy == fh - 1:
                blk[:] = trim
        elif style == "apartment":
            win = (yy == 1) & (uu % 3 != 0) & ~cor
            blk[win] = glass
            if yy == fh - 1:
                blk[:] = trim
        elif style == "office":
            blk[:] = wall  # glass
            spandrel = (yy == fh - 1) | cor | (uu % 6 == 0)
            blk[spandrel] = trim
        elif style == "shop":
            if fi == 0 and y < fh:
                blk[~cor] = ID["glass"]
                blk[cor] = trim
            else:
                win = (yy == 1) & (uu % 3 != 0) & ~cor
                blk[win] = ID["glass_pane"]
        elif style == "factory":
            if y >= H - 1 and y > 2:
                blk[(uu % 2 == 0) & ~cor] = ID["glass"]
            if y == 1:
                blk[cor] = trim
        elif style == "public":
            win = (yy == 1) & (uu % 4 != 0) & ~cor
            blk[win] = glass
            if yy == fh - 1:
                blk[:] = trim
        elif style == "temple":
            pillar = cor | (uu % 4 == 0)
            blk[pillar] = trim
            blk[(yy == 1) & ~pillar & (uu % 4 == 2)] = ID["spruce_planks"]
        elif style == "greenhouse":
            blk[:] = ID["glass"]
            blk[cor] = ID["iron_bars"]
        elif style == "tower_part":
            if H <= 30 and b.min_y > 0 and len(ex) > 40:  # a wide, short piece high up: a deck with windows
                blk[(yy % 3 == 1)] = ID["light_blue_stained_glass"]
        put(ex, base + y, ez, blk)
        # inside: air, floors every storey
        if fi > 0 and yy == 0 and y < H:
            put(ix, base + y, iz, floor_blk)
        else:
            put(ix, base + y, iz, AIR)
    # ground floor slab for raised parts / floor
    if b.min_y > 0:  # a raised part (min_height) gets its own floor
        xs, zs = np.nonzero(m)
        put(xs, base, zs, ID["smooth_stone"] if style != "house_jp" else ID["oak_planks"])
    # door: one gap on the longest street-facing wall (hash-chosen pixel of the lowest storey)
    if b.min_y == 0:
        dist0 = _dist(m)
        e0 = np.argwhere(m & (dist0 == 1))
        if len(e0):
            k = stable_hash("door", b.osm_id) % len(e0)
            dx, dz = e0[k]
            put(np.array([dx, dx]), np.array([base + 1, base + 2]), np.array([dz, dz]),
                ID["glass"] if style in ("office", "shop") else AIR)
    # balconies on the south-or-longest side of flats
    if style == "apartment" and bp.get("balconies", True) and H > fh:
        sides = _sides(masks[0][1])
        side = max(("s", "n", "e", "w"), key=lambda d: (sides[d].sum(), d == "s"))
        dx_, dz_ = _STEP[side]
        sx, sz = np.nonzero(sides[side])
        ox, oz = sx + dx_, sz + dz_
        ok = (ox >= 0) & (ox < w) & (oz >= 0) & (oz < h)
        ox, oz = ox[ok], oz[ok]
        free = ~occ[ox, oz] & ~m[ox, oz]
        ox, oz = ox[free], oz[free]
        for fl in range(1, H // fh):
            y = base + fl * fh
            put(ox, y, oz, ID["smooth_stone_slab|top"], only_air=True)
            put(ox, y + 1, oz, ID["iron_bars"], only_air=True)
    # shop awning over the ground floor, all round where free
    if style == "shop":
        ring = ndi.binary_dilation(m) & ~m & ~occ
        ax_, az_ = np.nonzero(ring)
        put(ax_, base + fh, az_, trim, only_air=True)
    _roof(put, b, m, occ, base, top, style, bp, hsh, gx, gz)


def _roof(put, b, m, occ, base, top, style, bp, hsh, gx, gz):
    shape = b.roof_shape or "flat"
    xs, zs = np.nonzero(m)
    if shape == "flat":
        rb = ID[_block(b.roof)]
        put(xs, top + 1, zs, rb)
        if style != "greenhouse":
            edge = m & (_dist(m) == 1)
            ex, ez = np.nonzero(edge)
            put(ex, top + 2, ez, ID[_block(b.trim or b.wall)] if style in ("office", "apartment", "public", "shop")
                else rb)
        if style in ("office", "apartment", "public") and m.sum() > 60:  # plant room on the roof
            inner = ndi.binary_erosion(m, iterations=3)
            cx, cz = np.mean(xs), np.mean(zs)
            box = inner & (np.abs(np.arange(m.shape[0])[:, None] - cx) <= 2) & (np.abs(np.arange(m.shape[1])[None, :] - cz) <= 2)
            bx, bz = np.nonzero(box)
            for dy in (2, 3, 4):
                put(bx, top + dy, bz, ID["light_gray_concrete"])
        if style == "factory" and m.sum() > 80:  # roof vents
            vent = m & (gx % 9 == 4) & (gz % 9 == 4) & (_dist(m) > 2)
            vx, vz = np.nonzero(vent)
            put(vx, top + 2, vz, ID["iron_block"])
        return
    fam = b.roof if b.roof in ROOF else "deepslate_tile"
    stairs, full, slab = ROOF[fam]
    dist = _dist(m)
    cap = b.roof_h or (8 if style == "temple" else 5)
    lv = _roof_levels(m, dist, shape, cap)
    up = _uphill(lv, m)
    wall = ID[_block(b.wall)]
    edge = m & (dist == 1)
    for d in ("e", "w", "s", "n", ""):
        sel = m & (up == d)
        if not sel.any():
            continue
        px, pz = np.nonzero(sel)
        L = lv[px, pz]
        # gable ends: the wall goes up to the roof surface
        on_edge = edge[px, pz]
        for k in range(1, int(L.max()) + 1 if len(L) else 1):
            s2 = on_edge & (L >= k)
            put(px[s2], top + k, pz[s2], wall)
        put(px, top + L, pz, ID[full])
        if d:
            put(px, top + L + 1, pz, ID[f"{stairs}|{d}"])
        elif slab:
            put(px, top + L + 1, pz, ID[f"{slab}|bottom"])
    # eaves: one (temples: two) rings of stairs outside the walls, sloping down
    if bp.get("eaves", True) and style in ("house_jp", "temple"):
        ring_prev = m
        for k in range(1, (3 if style == "temple" else 2)):
            ring = ndi.binary_dilation(ring_prev) & ~ring_prev & ~occ
            rx, rz = np.nonzero(ring)
            # face towards the building: the neighbour inside
            for d, (dx, dz) in _STEP.items():
                nx, nz = rx + dx, rz + dz
                ok = (nx >= 0) & (nx < m.shape[0]) & (nz >= 0) & (nz < m.shape[1])
                inside = np.zeros(rx.shape, dtype=bool)
                inside[ok] = ring_prev[nx[ok], nz[ok]]
                put(rx[inside], top + 1 - k, rz[inside], ID[f"{stairs}|{d}"], only_air=True)
            ring_prev = ring_prev | ring


# ---------------------------------------------------------------- structures (towers ...)
_STRUCT = {}


def structure_template(s):
    """Array of (dx, dy, dz, block) for a structure, cached by its parameters."""
    colour = (s.tags.get("colour") or s.tags.get("building:colour") or "").lower()
    name = (s.tags.get("name") or "") + (s.tags.get("name:en") or "")
    kind = s.kind
    con = s.construction
    lattice = con == "lattice" or (kind == "tower" and not con and ("東京タワー" in name or "Tokyo Tower" in name))
    marked = s.height >= 60  # aviation obstruction colours (orange / white bands)
    key = (kind, con, lattice, s.height, round(s.radius), colour, marked, s.tags.get("tower:type", ""))
    if key in _STRUCT:
        return _STRUCT[key]
    H = int(s.height)
    out = []
    band = lambda y: (ID["orange_concrete"] if (y * 14 // max(H, 1)) % 2 == 0 else ID["white_concrete"])
    if kind == "tower" and lattice:
        B = max(3, int(round(s.radius or H * 0.12)))
        top_w = 1.0
        brace = max(4, H // 22)

        def half(y):
            t = min(1.0, y / (0.92 * H))
            return top_w + (B - top_w) * (1 - t) ** 1.7

        for y in range(0, int(0.92 * H)):
            w_ = half(y)
            wi = int(round(w_))
            col = band(y) if marked else ID["light_gray_concrete"]
            th = max(1, int(round(w_ / 9)))
            for sx in (-1, 1):
                for sz in (-1, 1):
                    for a in range(th):
                        for c in range(th):
                            out.append((sx * (wi - a), y, sz * (wi - c), col))
            if y % brace == 0 and y > 0:  # horizontal frame
                for i in range(-wi, wi + 1):
                    out += [(i, y, -wi, col), (i, y, wi, col), (-wi, y, i, col), (wi, y, i, col)]
            # X bracing on the four faces
            ph = (y % brace) / brace
            off = int(round(-wi + 2 * wi * ph))
            for v in (off, -off):
                out += [(v, y, -wi, col), (v, y, wi, col), (-wi, y, v, col), (wi, y, v, col)]
        # observation decks (main and top) when tall
        for frac, hh in ((0.45, 4), (0.75, 3)) if H >= 80 else ():
            y0 = int(frac * H)
            wd = int(round(half(y0))) + 2
            for dy in range(hh + 1):
                yy = y0 + dy
                for i in range(-wd, wd + 1):
                    for j in range(-wd, wd + 1):
                        rim = max(abs(i), abs(j)) == wd
                        if dy in (0, hh):
                            out.append((i, yy, j, ID["light_gray_concrete"] if dy == 0 else ID["white_concrete"]))
                        elif rim:
                            out.append((i, yy, j, ID["glass"]))
        for y in range(int(0.92 * H), H + 1):  # antenna
            out.append((0, y, 0, ID["iron_bars"] if y < H - 2 else ID["red_concrete"]))
    elif kind == "tower" and (s.height >= 80 or con in ("freestanding", "concrete", "reinforced_concrete")):
        R0 = max(3.0, s.radius or H * 0.05)
        R1 = max(1.5, R0 * 0.35)
        mast0 = int(0.82 * H)
        obs = s.tags.get("tower:type") in ("observation", "communication") or H >= 150
        decks = ((0.55, 5, 4), (0.70, 3, 2)) if obs else ()
        for y in range(0, mast0):
            t = y / mast0
            r = R0 + (R1 - R0) * t ** 0.8
            ri = int(math.ceil(r))
            for i in range(-ri, ri + 1):
                for j in range(-ri, ri + 1):
                    d = math.hypot(i, j)
                    if r - 1.2 < d <= r:  # shell: white lattice pattern
                        ang = int((math.atan2(j, i) + math.pi) / (2 * math.pi) * 24 * max(1, r / 6))
                        lat = (ang + y // 3) % 3 == 0 or (ang - y // 3) % 3 == 0
                        out.append((i, y, j, ID["white_concrete"] if lat else ID["iron_bars"]))
                    elif d <= max(1.0, r * 0.3):  # core
                        out.append((i, y, j, ID["light_gray_concrete"]))
        for frac, hh, extra in decks:
            y0 = int(frac * H)
            t = y0 / mast0
            r = R0 + (R1 - R0) * t ** 0.8 + extra
            ri = int(math.ceil(r))
            for dy in range(hh + 1):
                for i in range(-ri, ri + 1):
                    for j in range(-ri, ri + 1):
                        d = math.hypot(i, j)
                        if d > r:
                            continue
                        if dy in (0, hh):
                            out.append((i, y0 + dy, j, ID["light_gray_concrete"]))
                        elif d > r - 1.2:
                            out.append((i, y0 + dy, j, ID["light_blue_stained_glass"]))
        for y in range(mast0, H + 1):  # antenna mast
            rr = 1 if y < mast0 + (H - mast0) * 0.6 else 0
            for i in range(-rr, rr + 1):
                for j in range(-rr, rr + 1):
                    out.append((i, y, j, ID["white_concrete"] if (y // 4) % 2 else ID["light_gray_concrete"]))
    elif kind == "chimney":
        r = max(1.0, s.radius or 1.5)
        ri = int(math.ceil(r))
        for y in range(0, H):
            col = ID["brick_block"] if not marked else (band(y) if y > H * 0.7 else ID["white_concrete"])
            for i in range(-ri, ri + 1):
                for j in range(-ri, ri + 1):
                    if r - 1.2 < math.hypot(i, j) <= r:
                        out.append((i, y, j, col))
    elif kind == "water_tower":
        tank = max(3, int(round(H * 0.2)))
        y_t = H - 2 * tank
        for y in range(0, max(1, y_t)):
            out.append((0, y, 0, ID["light_gray_concrete"]))
        for i in range(-tank, tank + 1):
            for j in range(-tank, tank + 1):
                for k in range(-tank, tank + 1):
                    if tank - 1.2 < math.sqrt(i * i + j * j + k * k) <= tank:
                        out.append((i, y_t + tank + k, j, ID["white_concrete"]))
    else:  # mast, small towers: thin lattice column with bands
        wd = 1 if H >= 40 else 0
        for y in range(0, H + 1):
            col = band(y) if marked else ID["iron_bars"]
            for i in (-wd, wd) if wd else (0,):
                for j in (-wd, wd) if wd else (0,):
                    out.append((i, y, j, col))
            if wd and y % 5 == 0:
                for i in range(-wd, wd + 1):
                    out += [(i, y, -wd, col), (i, y, wd, col), (-wd, y, i, col), (wd, y, i, col)]
    arr = np.array(out, dtype=np.int32) if out else np.zeros((0, 4), dtype=np.int32)
    if len(arr):  # one block per position (last wins)
        _, keep = np.unique(arr[:, :3], axis=0, return_index=True)
        arr = arr[np.sort(keep)]
    _STRUCT[key] = arr
    return arr


def render_structures(vol, structures, tx0, tz0, T):
    for s in structures:
        tmpl = structure_template(s)
        if not len(tmpl):
            continue
        ext = int(np.abs(tmpl[:, [0, 2]]).max()) + 1
        px, pz = int(np.floor(s.x)), int(np.floor(s.z))
        if px + ext < tx0 or px - ext >= tx0 + T or pz + ext < tz0 or pz - ext >= tz0 + T:
            continue
        xs = tmpl[:, 0] + px - tx0
        ys = tmpl[:, 1] + s.base_y + 1 - MIN_Y
        zs = tmpl[:, 2] + pz - tz0
        ok = (xs >= 0) & (xs < T) & (zs >= 0) & (zs < T) & (ys >= 1) & (ys < vol.shape[1])
        vol[xs[ok], ys[ok], zs[ok]] = tmpl[ok, 3]
