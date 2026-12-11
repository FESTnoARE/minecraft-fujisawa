"""Build the block volume for one generation tile."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .blocks import AIR, ID
from .osm import hash01, stable_hash
from .region import MAX_Y, MIN_Y, TILE

T = TILE
M = 32  # margin around a tile so filters, roofs and trees agree across tile edges
W = T + 2 * M
H = MAX_Y - MIN_Y
YS = np.arange(MIN_Y, MAX_Y, dtype=np.int32)

# Land cover codes
(LC_NONE, LC_RES, LC_GRASS, LC_FARM, LC_ORCHARD, LC_FOREST, LC_PITCH, LC_PAVED,
 LC_SAND, LC_ROCK) = range(10)
LU_ORDER = [("residential", LC_RES), ("forest", LC_FOREST), ("farmland", LC_FARM), ("grass", LC_GRASS),
            ("orchard", LC_ORCHARD), ("pitch", LC_PITCH), ("paved", LC_PAVED), ("sand", LC_SAND),
            ("rock", LC_ROCK)]
SURFACE = {"asphalt": ID["gray_concrete"], "dirt": ID["grass_path"], "gravel": ID["gravel"],
           "paving": ID["polished_andesite"]}


@dataclass
class Context:
    region: object
    params: dict
    index: object = None  # osm.Index
    dem: object = None  # object with sample(lat, lon) -> metres (NaN = no data)
    field: object = None  # landmark maps: synthesised terrain between landmarks (landmap.build_field)
    aerial: object = None  # {"src", "z"}: land cover classified from aerial photos (sources/aerial.py)

    def ground(self, x0, z0, w, h):
        """Float y of the ground for block centres, array indexed [x, z]."""
        X, Z = np.meshgrid(x0 + np.arange(w) + 0.5, z0 + np.arange(h) + 0.5, indexing="ij")
        return self.ground_at(X, Z)

    def elevation_at(self, xs, zs):
        if self.region.mode == "landmarks":
            return self.region.elevation(xs, zs, self.dem, self.field, self.params["landmap"]["relief"])
        lat, lon = self.region.to_latlon(np.asarray(xs, dtype=np.float64), np.asarray(zs, dtype=np.float64))
        return self.dem.sample(lat, lon)

    def ground_at(self, xs, zs):
        e = self.elevation_at(xs, zs)
        e = np.where(np.isnan(e), self.region.vertical.base_elev, e)
        return self.region.elev_to_y(e)


class Canvas:
    """PIL raster over the tile window; arrays come back indexed [x, z]."""

    def __init__(self, wx0, wz0, mode="L", fill=0):
        self.wx0, self.wz0 = wx0, wz0
        self.img = Image.new(mode, (W, W), fill)
        self.d = ImageDraw.Draw(self.img)

    def _xy(self, coords):
        return [(x - self.wx0 - 0.5, z - self.wz0 - 0.5) for x, z in coords]

    def poly(self, geom, value, hole=0):
        polys = geom.geoms if hasattr(geom, "geoms") else [geom]
        for p in polys:
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            self.d.polygon(self._xy(p.exterior.coords), fill=value)
            for ring in p.interiors:
                self.d.polygon(self._xy(ring.coords), fill=hole)

    def line(self, coords, value, width):
        pts = self._xy(coords)
        if width <= 1:
            self.d.line(pts, fill=value, width=1)
            return
        self.d.line(pts, fill=value, width=int(width), joint="curve")
        r = width / 2
        for x, z in (pts[0], pts[-1]):
            self.d.ellipse([x - r, z - r, x + r, z + r], fill=value)

    def array(self):
        return np.asarray(self.img).T.copy()


# ---------------------------------------------------------------- trees
_TEMPLATES = {}
_WOOD = {"cedar": ("spruce_log", "spruce_leaves"), "oak": ("oak_log", "oak_leaves"),
         "birch": ("birch_log", "birch_leaves"), "acacia": ("acacia_log", "acacia_leaves"),
         "jungle": ("jungle_log", "jungle_leaves")}


def _tree(kind, height, variant):
    """Array of (dx, dy, dz, block) offsets relative to the ground block under the trunk."""
    key = (kind, height, variant)
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    out = []
    rng = np.random.default_rng(stable_hash(key))
    log, leaf = (ID[n] for n in _WOOD[kind])
    if kind == "cedar":  # Japanese cedar: tall straight trunk, narrow cone ending in a leafy tip
        crown0 = int(height * 0.35)
        trunk = height - 1  # the top of the tree is leaves, not a bare log
        for y in range(1, trunk + 1):
            out.append((0, y, 0, log))
        for y in range(crown0, height + 1):
            t = (height - y) / max(1, height - crown0)
            r = 0.6 + 2.4 * t
            if (y - crown0) % 3 == 2:
                r *= 0.7  # slight layering of the branches
            r = max(r, 1.0)  # every layer keeps at least the four leaves around the trunk
            ri = int(np.ceil(r))
            for dx in range(-ri, ri + 1):
                for dz in range(-ri, ri + 1):
                    if (dx or dz) and dx * dx + dz * dz <= r * r:
                        out.append((dx, y, dz, leaf))
        for y in range(trunk + 1, height + 2):  # leaves on the trunk's axis above the last log
            out.append((0, y, 0, leaf))
    elif kind == "acacia":  # umbrella crown
        trunk = max(3, int(height * 0.7))
        for y in range(1, trunk + 1):
            out.append((0, y, 0, log))
        R = 2.5 + height * 0.2
        Ri = int(np.ceil(R))
        for dy in (0, 1):
            r = R if dy == 0 else R * 0.6
            for dx in range(-Ri, Ri + 1):
                for dz in range(-Ri, Ri + 1):
                    if dx * dx + dz * dz <= r * r:
                        out.append((dx, trunk + 1 + dy, dz, leaf))
    else:  # broadleaf (konara oak / birch / jungle)
        trunk = max(3, int(height * 0.55))
        for y in range(1, trunk + 1):
            out.append((0, y, 0, log))
        cy = trunk + 1
        R = 2.2 + height * 0.15
        Ri = int(np.ceil(R))
        for dy in range(-2, Ri + 1):
            for dx in range(-Ri, Ri + 1):
                for dz in range(-Ri, Ri + 1):
                    d2 = dx * dx + (dy * 1.4) ** 2 + dz * dz
                    if d2 <= R * R and rng.random() > 0.08 * d2 / (R * R) * 3:
                        if not (dx == 0 and dz == 0 and dy <= 0):
                            out.append((dx, cy + dy, dz, leaf))
    arr = np.array(out, dtype=np.int32)
    _TEMPLATES[key] = arr
    return arr


_TOWERS = {}


def _tower_template(height=36):
    if height in _TOWERS:
        return _TOWERS[height]
    out = []
    bars = ID["iron_bars"]
    for y in range(1, height + 1):
        half = max(1, int(round(3 - 2.0 * y / height)))
        for sx in (-half, half):
            for sz in (-half, half):
                out.append((sx, y, sz, bars))
        if y % 6 == 0 or y == height:
            for i in range(-half, half + 1):
                out += [(i, y, -half, bars), (i, y, half, bars), (-half, y, i, bars), (half, y, i, bars)]
        if y in (height - 6, height - 12):  # cross arms
            for i in range(-6, 7):
                out.append((i, y, 0, bars))
    _TOWERS[height] = np.array(out, dtype=np.int32)
    return _TOWERS[height]


def _stamp(vol, tmpl, x, base_y, z, only_air=True):
    """Stamp template at core coords (x, z), base_y = y of the ground block."""
    xs = tmpl[:, 0] + x
    ys = tmpl[:, 1] + base_y - MIN_Y
    zs = tmpl[:, 2] + z
    ok = (xs >= 0) & (xs < T) & (zs >= 0) & (zs < T) & (ys >= 0) & (ys < H)
    xs, ys, zs, bl = xs[ok], ys[ok], zs[ok], tmpl[ok, 3]
    if only_air:
        free = vol[xs, ys, zs] == AIR
        xs, ys, zs, bl = xs[free], ys[free], zs[free], bl[free]
    vol[xs, ys, zs] = bl


def _lowpass(fn, wx0, wz0, step=32, pad=512, sigma=4.0):
    """Large-scale surface of fn(X, Z) over the tile window: a coarse grid aligned to world
    coords, blurred, then interpolated -> identical results in every tile."""
    cx0 = (wx0 - pad) // step * step
    cz0 = (wz0 - pad) // step * step
    n = (W + 2 * pad) // step + 2
    X, Z = np.meshgrid(cx0 + np.arange(n) * step, cz0 + np.arange(n) * step, indexing="ij")
    coarse = ndi.gaussian_filter(fn(X, Z), sigma=sigma, mode="nearest")
    fx = (wx0 + np.arange(W) + 0.5 - cx0) / step
    fz = (wz0 + np.arange(W) + 0.5 - cz0) / step
    FX, FZ = np.meshgrid(fx, fz, indexing="ij")
    return ndi.map_coordinates(coarse, [FX, FZ], order=1, mode="nearest")


_HP_STD = {}


def _iso_detail(wx0, wz0, scale, seed=11):
    """Isotropic hills (fractal noise minus its large-scale surface), unit standard deviation."""
    from .landmap import fbm
    key = (round(scale, 6), seed)
    if key not in _HP_STD:  # std depends only on the scale: measure once on a fixed window
        n0 = fbm(*np.meshgrid(np.arange(W) + 0.5, np.arange(W) + 0.5, indexing="ij"), scale, seed=seed)
        _HP_STD[key] = float(np.std(n0 - _lowpass(lambda X, Z: fbm(X, Z, scale, seed=seed), 0, 0))) or 1.0
    X, Z = np.meshgrid(wx0 + np.arange(W) + 0.5, wz0 + np.arange(W) + 0.5, indexing="ij")
    hp = fbm(X, Z, scale, seed=seed) - _lowpass(lambda X, Z: fbm(X, Z, scale, seed=seed), wx0, wz0)
    return hp / _HP_STD[key]


def _relief(ctx, wx0, wz0, gyf):
    """Scale terrain relief by the local compression around a large-scale base surface,
    so compressed parts don't get steeper. Identity without landmarks."""
    reg = ctx.region
    if reg.mode != "area" or not reg.landmarks or not ctx.params["terrain"]["relief_follows_compression"]:
        return gyf
    base = _lowpass(ctx.ground_at, wx0, wz0)
    Xb, Zb = np.meshgrid(wx0 + np.arange(W) + 0.5, wz0 + np.arange(W) + 0.5, indexing="ij")
    c, a = reg.metric(Xb, Zb)
    detail = gyf - base
    # Where only one axis is compressed, the real detail is squashed into streaks along the other
    # axis. Replace that part by isotropic hills of the same local roughness (RMS). The window
    # filter stays inside the tile margin (sigma 8 x truncate 4 = 32 = M), so tiles agree.
    if a.min() < 0.999:  # a: 1 = isotropic, 1/compress in a band of the axis warp
        rms = np.sqrt(ndi.gaussian_filter(detail * detail, sigma=8.0, truncate=4.0, mode="nearest"))
        detail = a * detail + (1 - a) * _iso_detail(wx0, wz0, reg.scale) * rms
    return base + detail * c


# ---------------------------------------------------------------- main
def build_tile(tx0, tz0, ctx):
    """Return (vol[x, y, z] uint16, top_y[x, z], top_block[x, z]) for the tile at (tx0, tz0)."""
    index, P, reg = ctx.index, ctx.params, ctx.region
    f = index.f
    wx0, wz0 = tx0 - M, tz0 - M
    gyf = _relief(ctx, wx0, wz0, ctx.ground(wx0, wz0, W, W))
    gy = np.round(gyf).astype(np.int32)
    qbox = (wx0, wz0, wx0 + W, wz0 + W)
    gx = wx0 + np.arange(W)[:, None]  # global coords, broadcastable [x, z]
    gz = wz0 + np.arange(W)[None, :]
    # Sizes of trees, yards ... use the true-scale metres per block everywhere: the compression is
    # different in every tile, and per-tile sizes left straight seams along tile edges.
    ls = float(reg.scale)
    vscale = reg.vertical.m_per_block
    veg, obj, inf = P["vegetation"], P["objects"], P["landuse_infer"]

    # --- land cover
    lc = Canvas(wx0, wz0)
    fid = Canvas(wx0, wz0, mode="I", fill=0)  # which farmland polygon (index + 1) covers each column
    for name, code in LU_ORDER:
        for i in index.query("lu_" + name, *qbox):
            lc.poly(f.landuse[name][i], code)
            if code == LC_FARM:
                fid.poly(f.landuse[name][i], int(i) + 1)
    lc = lc.array()
    fid = fid.array().astype(np.int64)

    # --- water (inland) and sea
    wd = Canvas(wx0, wz0)
    lk = Canvas(wx0, wz0, mode="I", fill=-9999)  # flat surface y of lakes / ponds
    levels = getattr(f, "water_level", None) or []
    for i in index.query("water", *qbox):
        wd.poly(f.water[i], 2)
        if i < len(levels) and levels[i] is not None:
            lk.poly(f.water[i], int(levels[i]), hole=-9999)
    for i in sorted(index.query("waterways", *qbox), key=lambda i: f.waterways[i][2]):
        line, width, depth = f.waterways[i]
        wd.line(line.coords, depth, width)
    wdep = wd.array().astype(np.int32)
    water = wdep > 0
    sc = Canvas(wx0, wz0)
    for i in index.query("sea", *qbox):
        sc.poly(f.sea[i], 1)
    sea = sc.array() > 0
    if reg.mode == "landmarks":  # synthesised land below sea level between landmarks
        # (0 m counts: some elevation sources give the sea as 0 m)
        sea |= ~reg.inside(gx + 0.5, gz + 0.5) & (gyf <= float(reg.vertical.y(0.05)))

    # --- roads (ground level) and bridges
    rs, rp = Canvas(wx0, wz0), Canvas(wx0, wz0)
    bdeck = Canvas(wx0, wz0, mode="I", fill=-9999)
    bsurf = Canvas(wx0, wz0)
    surf_codes = {k: n + 1 for n, k in enumerate(SURFACE)}
    road_ids = sorted(index.query("roads", *qbox), key=lambda i: f.roads[i].priority)
    for i in road_ids:
        r = f.roads[i]
        if r.tunnel:
            continue
        if r.bridge and r.deck is not None:
            c = list(r.line.coords)
            for k in range(len(c) - 1):
                deck = int(round((r.deck[k] + r.deck[k + 1]) / 2))
                bdeck.line([c[k], c[k + 1]], deck, r.width + 2)
                bsurf.line([c[k], c[k + 1]], surf_codes[r.surface], r.width)
        else:
            rs.line(r.line.coords, surf_codes[r.surface], r.width)
            rp.line(r.line.coords, r.priority, r.width)
    road_s, road_p = rs.array(), rp.array()
    deck_y, deck_s = bdeck.array().astype(np.int32), bsurf.array()
    road = road_s > 0
    is_deck = deck_y > -9999

    # --- buildings
    bc = Canvas(wx0, wz0, mode="I", fill=-1)
    blist_all = index.query("buildings", *qbox)
    blist = [i for i in blist_all if getattr(f.buildings[i], "min_y", 0) == 0]  # parts standing on the ground
    for n, i in enumerate(blist):
        bc.poly(f.buildings[i].poly, n)
    bidx = bc.array().astype(np.int32)
    # roads win over buildings (a misplaced footprint must not block the street)
    road_clear = road & (road_p >= 2)
    bidx[road_clear] = -1
    bmask = bidx >= 0

    # --- derived terrain metrics
    smooth = ndi.gaussian_filter(gyf, 2.0)
    gzz, gxx = np.gradient(smooth, axis=1), np.gradient(smooth, axis=0)
    slope = np.hypot(gxx, gzz)
    rel = gyf - ndi.minimum_filter(smooth, size=41)
    yard = 2 * max(1, int(round(inf["yard_radius_m"] / ls))) + 1
    near_bld = ndi.maximum_filter(bmask, size=yard)

    feat = P["features"]
    # Land use OSM does not map: classified from aerial photos where we have them
    if ctx.aerial and (lc == LC_NONE).any():
        lc = _aerial_cover(ctx, reg, lc, wx0, wz0, slope, inf, feat, bmask)

    # Fill the rest from the terrain: yards near houses, fields on flat valley floors, forest on slopes.
    unk = lc == LC_NONE
    if inf["enabled"]:
        lc = np.where(unk & near_bld, LC_RES, lc)
        unk = lc == LC_NONE
        flat = (slope < inf["flat_slope"]) & (rel < inf["rel_height"])
        flat = ndi.binary_opening(flat, structure=np.ones((9, 9), bool))  # drop thin strips on hillsides
        flat_lc = LC_FARM if feat["farmland"] else LC_GRASS
        slope_lc = LC_FOREST if feat["forest"] else LC_GRASS
        lc_inf = np.where(unk & flat, flat_lc, np.where(unk, slope_lc, lc))
        if reg.mode == "landmarks" and ctx.field is not None and "cover" in ctx.field:
            # synthesised land between landmarks: patches in the shares of the landmarks around
            from .landmap import cover_at
            syn = unk & ~reg.inside(gx + 0.5, gz + 0.5)
            if syn.any():
                Xs = np.broadcast_to(gx, (W, W))[syn] + 0.5
                Zs = np.broadcast_to(gz, (W, W))[syn] + 0.5
                cv = cover_at(ctx.field, Xs, Zs, reg.scale)
                pick = np.array([LC_FOREST if feat["forest"] else LC_GRASS, flat_lc, LC_GRASS])
                code = np.where(cv >= 0, pick[np.maximum(cv, 0)], lc_inf[syn])
                code = np.where((code == flat_lc) & ~flat[syn], slope_lc, code)  # fields only on flat land
                lc_inf[syn] = code
        lc = lc_inf
    else:
        lc = np.where(unk, LC_GRASS, lc)
    lc = np.where((lc == LC_FARM) & (slope > 0.25), LC_GRASS, lc)

    # --- per-column top
    water = water & ~road & ~bmask
    lake = lk.array().astype(np.int32)
    is_lake = water & (lake > -9999)
    # rivers and streams: the lowest ground around (wider window = fewer, more even steps)
    lvl = ndi.minimum_filter(np.where(water & ~is_lake, gy, 10000), size=13)
    lvl = np.where(water, np.minimum(lvl, gy), gy)
    lvl = np.where(is_lake, lake, lvl)
    bed = np.maximum(lvl - wdep, MIN_Y + 2)
    bed = np.where(is_lake, np.maximum(np.minimum(bed, gy), MIN_Y + 2), bed)
    sea = sea & ~road & ~bmask
    sea_y = int(P["terrain"]["sea_y"])
    road_y = np.round(ndi.uniform_filter(gyf, size=7)).astype(np.int32)
    road = road & ~bmask

    top = gy.copy()
    top = np.where(water, bed, top)
    top = np.where(sea, np.minimum(gy, sea_y - 3), top)
    top = np.where(road, road_y, top)
    surf_lut = np.zeros(len(SURFACE) + 1, dtype=np.int32)
    for k, n in surf_codes.items():
        surf_lut[n] = SURFACE[k]

    # top block from land cover
    h1 = hash01(stable_hash("lc"), gx, gz)
    topb = np.full((W, W), ID["grass_block"], dtype=np.int32)
    forest = lc == LC_FOREST
    # forest floor in patches a few blocks across, not a block-by-block speckle: Gaussian-blurred
    # hash noise (sigma 2 -> std ~0.041 around 0.5), cut at fixed normal quantiles so tiles agree
    fn = (ndi.gaussian_filter(h1, 2.0, truncate=3.0) - 0.5) / 0.0407
    topb = np.where(forest & (fn < -0.39), ID["podzol"], topb)  # ~35 %
    topb = np.where(forest & (fn > 1.48), ID["coarse_dirt"], topb)  # ~7 %
    topb = np.where(forest & (fn > 1.17) & (fn <= 1.48), ID["moss_block"], topb)  # ~5 %
    topb = np.where(lc == LC_PAVED, ID["light_gray_concrete"], topb)
    topb = np.where(lc == LC_SAND, ID["sand"], topb)
    topb = np.where(lc == LC_ROCK, ID["stone"], topb)
    farm = lc == LC_FARM
    crops = obj["crops"]["on"]
    ditch, ridge, fallow = _field_plots(farm, fid, f.landuse.get("farmland", []), gx, gz, ls)
    land = ~water & ~sea & ~road & ~bmask  # no ditches or ridges across ponds, rivers and roads
    ditch = ditch & land if crops else np.zeros_like(farm)
    ridge = ridge & land & ~ditch
    field = farm & ~ditch & ~ridge
    topb = np.where(field, ID["farmland"] if crops else ID["grass_block"], topb)
    topb = np.where(field & fallow, ID["grass_block"], topb)  # some plots lie fallow
    field = field & ~fallow
    topb = np.where(ridge, ID["grass_path"], topb)
    topb = np.where(lc == LC_PITCH, ID["grass_block"], topb)
    topb = np.where(steep := (slope > P["terrain"]["cliff_slope"]) & ~farm, ID["stone"], topb)
    topb = np.where(water, np.where(wdep >= 3, ID["gravel"], ID["dirt"]), topb)
    topb = np.where(sea, ID["sand"], topb)
    topb = np.where(road, surf_lut[road_s], topb)
    if obj["centre_lines"]["on"]:  # centre line on wide paved roads
        topb = np.where(road & (road_p >= 5) & (road_s == surf_codes["asphalt"]) & ((gx + gz) % 8 < 3) &
                        _centre_line(road_p >= 5), ID["white_concrete"], topb)
    topb = np.where(bmask, ID["oak_planks"], topb)

    # Building floor level
    b_base = np.full((W, W), 0, dtype=np.int32)
    for n, i in enumerate(blist):
        b_base[bidx == n] = f.buildings[i].base_y
    top = np.where(bmask, b_base, top)
    top = np.clip(top, MIN_Y + 1, MAX_Y - 30)  # leave room for trees / roofs above the highest ground

    # --- core volume
    c = slice(M, M + T)
    ctop, ctopb = top[c, c], topb[c, c]
    Y = YS[None, :, None]
    t3 = ctop[:, None, :]
    vol = np.where(Y <= t3 - 4, ID["stone"], AIR).astype(np.uint16)
    vol[(Y > t3 - 4) & (Y < t3)] = ID["dirt"]
    ii, kk = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
    vol[ii, ctop - MIN_Y, kk] = ctopb
    vol[:, 0, :] = ID["bedrock"]
    # stone faces on cliffs: replace dirt under stone tops
    cst = steep[c, c]
    for d in range(1, 4):
        sel = cst & (ctop - d > MIN_Y)
        vol[ii[sel], ctop[sel] - d - MIN_Y, kk[sel]] = ID["stone"]

    # water
    cw = water[c, c] | ditch[c, c]
    clvl = np.where(ditch[c, c], ctop, lvl[c, c])
    wmask = cw[:, None, :] & (Y > t3) & (Y <= clvl[:, None, :])
    vol[wmask] = ID["water"]
    dsel = ditch[c, c] & ~water[c, c] & ~road[c, c] & ~bmask[c, c]
    vol[ii[dsel], ctop[dsel] - MIN_Y, kk[dsel]] = ID["water"]
    if sea.any():
        smask = sea[c, c][:, None, :] & (Y > t3) & (Y <= sea_y)
        vol[smask] = ID["water"]

    # crops and small plants
    above = np.clip(ctop + 1 - MIN_Y, 0, H - 1)
    if crops:
        cf = field[c, c] & ~road[c, c] & ~bmask[c, c] & ~water[c, c]
        vol[ii[cf], above[cf], kk[cf]] = ID["wheat"]
    hh = h1[c, c]
    plants = veg["plants"]
    grassy = (ctopb == ID["grass_block"]) & ~road[c, c] & ~bmask[c, c]
    g1 = grassy & (hh * 7 % 1 < 0.18 * plants) & (lc[c, c] != LC_PITCH)
    vol[ii[g1], above[g1], kk[g1]] = ID["short_grass"]
    fo = forest[c, c] & ~road[c, c] & ~water[c, c] & (hh * 13 % 1 < 0.07 * plants)
    vol[ii[fo], above[fo], kk[fo]] = ID["fern"]

    # --- buildings (styles, roofs, balconies ...) and structures (towers, masts, chimneys)
    from . import buildings as bld
    bld.render(vol, [f.buildings[i] for i in blist_all], tx0, tz0, wx0, wz0, W, M, bmask, P, vscale,
               roads=road_clear)
    if obj.get("structures", {"on": True})["on"] and getattr(f, "structures", None):
        bld.render_structures(vol, f.structures, tx0, tz0, T)

    # --- bridges
    cdeck, cdeck_s = deck_y[c, c], deck_s[c, c]
    dsel = is_deck[c, c] & (cdeck > ctop)
    if dsel.any():
        bx, bz = np.nonzero(dsel)
        dy = cdeck[bx, bz] - MIN_Y
        ok = (dy > 0) & (dy < H - 3)
        bx, bz, dy = bx[ok], bz[ok], dy[ok]
        s = cdeck_s[bx, bz]
        blk = np.where(s > 0, surf_lut[s], ID["stone_bricks"]).astype(np.uint16)
        vol[bx, dy, bz] = blk
        vol[bx, dy - 1, bz] = ID["stone_bricks"]
        for k in (1, 2, 3):
            vol[bx, dy + k, bz] = AIR
        if obj["bridge_rails"]["on"]:
            rail = (cdeck_s[bx, bz] == 0)
            vol[bx[rail], dy[rail] + 1, bz[rail]] = ID["iron_bars"]

    # --- guardrails where a road runs along a drop
    if obj["guardrails"]["on"]:
        drop = road & ~ndi.binary_erosion(road) & (ndi.minimum_filter(gy, size=3) <= road_y - 3)
        gsel = drop[c, c]
        if gsel.any():
            gx_, gz_ = np.nonzero(gsel)
            vol[gx_, ctop[gx_, gz_] + 1 - MIN_Y, gz_] = ID["iron_bars"]

    # --- trees
    blocked = road | bmask | water | is_deck | ditch | sea
    blocked = ndi.binary_dilation(blocked, iterations=1)
    species = veg["species"]
    tot = max(1e-9, sum(species.values()))
    order = [(k, v / tot * 100) for k, v in species.items() if v > 0]
    ch_lo, ch_hi = veg["cedar_height"]
    bh_lo, bh_hi = veg["broadleaf_height"]
    hs = 1.0 / ls  # tree sizes are real metres
    for kind_lc, cell_m, prob in ((LC_FOREST, 5, 0.85), (LC_RES, 13, 0.35), (LC_GRASS, 17, 0.3),
                                  (LC_ORCHARD, 6, 0.9), (LC_FARM, 41, 0.15)):
        cell = max(3, int(round(cell_m / ls)))
        prob = min(1.0, prob * veg["density"])
        cx0, cz0 = (tx0 - 6) // cell, (tz0 - 6) // cell
        cx1, cz1 = (tx0 + T + 6) // cell, (tz0 + T + 6) // cell
        for cx in range(cx0, cx1 + 1):
            for cz in range(cz0, cz1 + 1):
                hsh = stable_hash("t", kind_lc, cx, cz)
                if (hsh & 0xFFFF) / 65536.0 > prob:
                    continue
                px = cx * cell + (hsh >> 16) % cell
                pz = cz * cell + (hsh >> 24) % cell
                wx, wz = px - wx0, pz - wz0
                if not (0 <= wx < W and 0 <= wz < W) or lc[wx, wz] != kind_lc or blocked[wx, wz]:
                    continue
                if kind_lc == LC_FARM and lc[wx, wz] == LC_FARM and not ridge[wx, wz]:
                    continue
                r = (hsh >> 4) % 100
                if kind_lc == LC_FOREST:
                    acc, kind = 0.0, order[-1][0] if order else "oak"
                    for k, share in order:
                        acc += share
                        if r < acc:
                            kind = k
                            break
                elif kind_lc == LC_ORCHARD:
                    kind = "oak"
                else:
                    kind = "oak" if r < 70 else ("cedar" if r < 85 else "birch")
                if kind == "cedar":
                    height = ch_lo + (hsh >> 9) % (ch_hi - ch_lo + 1)
                else:
                    height = bh_lo + (hsh >> 9) % (bh_hi - bh_lo + 1)
                if kind_lc == LC_ORCHARD:
                    height = 4
                if hs != 1.0:
                    height = max(3, int(round(height * hs)))
                tmpl = _tree(kind, height, (hsh >> 13) % 3)
                _stamp(vol, tmpl, px - tx0, int(top[wx, wz]), pz - tz0)

    # --- utility poles, street lights and pylons
    pole_h = max(3, int(round(9 / vscale)))
    for pts, lamp in ((f.poles, False), (f.lights, True)):
        for (x, z) in pts:
            px, pz = int(np.floor(x)), int(np.floor(z))
            if not (tx0 <= px < tx0 + T and tz0 <= pz < tz0 + T):
                continue
            wx, wz = px - wx0, pz - wz0
            if road[wx, wz] or bmask[wx, wz] or water[wx, wz] or is_deck[wx, wz] or sea[wx, wz]:
                continue
            y0 = int(top[wx, wz]) - MIN_Y
            hgt = pole_h if not lamp else max(3, int(round(5 / vscale)))
            vol[px - tx0, y0 + 1:min(H, y0 + 1 + hgt), pz - tz0] = ID["andesite_wall"]
            if lamp and y0 + 1 + hgt < H:
                vol[px - tx0, y0 + 1 + hgt, pz - tz0] = ID["lantern"]
    if obj["towers"]["on"]:
        tower = _tower_template(max(8, int(round(36 / vscale))))
        for (x, z) in f.towers:
            px, pz = int(np.floor(x)), int(np.floor(z))
            if not (tx0 - 8 <= px < tx0 + T + 8 and tz0 - 8 <= pz < tz0 + T + 8):
                continue
            wx, wz = px - wx0, pz - wz0
            _stamp(vol, tower, px - tx0, int(top[wx, wz]), pz - tz0, only_air=False)

    # --- area map cut to a drawn shape: outside it, the flat world (or the sea)
    if getattr(reg, "shape_xz", None) is not None:
        _cut_to_shape(vol, reg, tx0, tz0, sea_y)


    # topmost block for previews
    nz = vol != AIR
    top_y = H - 1 - np.argmax(nz[:, ::-1, :], axis=1)
    top_block = vol[ii, top_y, kk]
    return vol, top_y + MIN_Y, top_block


def _cut_to_shape(vol, reg, tx0, tz0, sea_y):
    """Columns outside the region's shape: the superflat layers Bedrock generates beyond the map
    (bedrock, 2 dirt, grass at y -61), or sea up to sea_y over sand (as deep as the map's sea)."""
    cx = tx0 + np.arange(T)[:, None] + 0.5
    cz = tz0 + np.arange(T)[None, :] + 0.5
    out = ~reg.in_shape(cx, cz)
    if not out.any():
        return
    col = np.full(vol.shape[1], AIR, vol.dtype)
    col[0] = ID["bedrock"]
    if reg.outside == "sea" and sea_y > MIN_Y + 1:
        floor = max(MIN_Y + 1, sea_y - 3)  # as deep as the map's own sea
        col[1:floor - MIN_Y] = ID["stone"]
        col[floor - MIN_Y] = ID["sand"]
        col[floor - MIN_Y + 1:sea_y - MIN_Y + 1] = ID["water"]
    else:
        col[1:3] = ID["dirt"]
        col[3] = ID["grass_block"]
    vt = vol.transpose(0, 2, 1)  # [x, z, y] view
    vt[out] = col


def _aerial_cover(ctx, reg, lc, wx0, wz0, slope, inf, feat, bmask_near):
    """Unknown land cover from the photo classes (forest, grass, fields, built-up). Water and
    unclear pixels stay unknown (shadows of tall buildings look like water)."""
    from .sources import aerial
    X, Z = np.meshgrid(wx0 + np.arange(W) + 0.5, wz0 + np.arange(W) + 0.5, indexing="ij")
    unk = lc == LC_NONE
    if reg.mode == "landmarks":  # photos only of the real places, not of the land between them
        unk &= reg.inside(X, Z)
    if not unk.any():
        return lc
    lat, lon = reg.to_latlon(X[unk], Z[unk])
    cls = np.zeros((W, W), dtype=np.uint8)
    cls[unk] = aerial.sample(ctx.aerial["src"], ctx.aerial["z"], lat, lon, fetch=False)
    cls = _patches(cls, float(reg.scale))
    flat = slope < inf["flat_slope"] * 1.5
    built = cls == aerial.BUILT
    # Grey that is not near a building is mostly leafless trees or a dry meadow in winter photos:
    # meadow, not concrete. Near buildings it is roofs and yards: yards, never concrete - the
    # buildings keep their OSM shapes instead of merging with grey ground around them.
    near = ndi.maximum_filter(bmask_near, size=_odd(30 / float(reg.scale), 3, 2 * M - 1))
    # Only large flat patches of bare soil are fields; small ones are dry grass (a field of a few
    # blocks among the meadow is the mottled look we do not want)
    field = unk & (cls == aerial.FIELD)
    big = ndi.binary_opening(field & flat, structure=np.ones((_odd(24 / float(reg.scale), 1, 21),) * 2, bool))
    out = lc.copy()
    out[unk & (cls == aerial.FOREST)] = LC_FOREST if feat["forest"] else LC_GRASS
    out[unk & (cls == aerial.GRASS)] = LC_GRASS
    out[field] = np.where(big & feat["farmland"], LC_FARM, LC_GRASS)[field]
    out[unk & built] = np.where(near, LC_RES, LC_GRASS)[unk & built]
    return out


def _odd(blocks, lo, hi):
    """Odd filter size of about `blocks`, within [lo, hi]."""
    n = int(np.clip(round(blocks), lo, hi))
    return n if n % 2 else n + 1 if n < hi else n - 1


def _patches(cls, ls):
    """Photo classes as patches: the most common class over ~10 m, so a meadow is one meadow and
    not a speckle of grass, soil and shrubs. Unknown pixels (0) stay unknown."""
    from .sources import aerial
    size = _odd(10 / ls, 1, 2 * M - 1)
    if size <= 1:
        return cls
    votes = np.stack([ndi.uniform_filter((cls == c).astype(np.float32), size) for c in range(1, len(aerial.CLASSES))])
    out = (votes.argmax(axis=0) + 1).astype(np.uint8)
    return np.where(cls == 0, 0, out)


def _field_plots(farm, fid, polys, gx, gz, ls):
    """Ridges (畦), irrigation ditches and fallow plots of farmland.

    Plots are the cells of a jittered Voronoi pattern (irregular, like real field patterns; a
    regular grid showed as stripes over large flat areas). For field polygons the pattern is
    stretched along the field's long axis (~36 x 22 m plots), elsewhere it is ~32 m round.
    Ridges run along plot borders; about a quarter of the borders carry a ditch. World
    coordinates throughout, so every tile agrees."""
    W_ = farm.shape[0]
    X = np.broadcast_to(gx, (W_, W_)).astype(np.float64)
    Z = np.broadcast_to(gz, (W_, W_)).astype(np.float64)
    U, V = X / (32 / ls), Z / (32 / ls)  # plot units
    for k in np.unique(fid[farm]):
        if k <= 0 or k > len(polys):
            continue
        sel = farm & (fid == k)
        ang, ox, oz = _field_frame(polys[k - 1])
        ca, sa = np.cos(ang), np.sin(ang)
        dx, dz = X[sel] - ox, Z[sel] - oz
        U[sel] = (dx * ca + dz * sa) / (36 / ls) + k * 0.37  # each field its own pattern
        V[sel] = (-dx * sa + dz * ca) / (22 / ls)
    seed = stable_hash("plots")
    iu, iv = np.floor(U).astype(np.int64), np.floor(V).astype(np.int64)
    best = np.full(U.shape, np.inf)
    cell = np.zeros(U.shape, dtype=np.int64)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            cu, cv = iu + du, iv + dv
            px = cu + 0.15 + 0.7 * hash01(seed, cu, cv)
            pz = cv + 0.15 + 0.7 * hash01(seed + 1, cu, cv)
            d = (U - px) ** 2 + (V - pz) ** 2
            better = d < best
            best = np.where(better, d, best)
            cell = np.where(better, cu * 1000003 + cv, cell)
    cell = cell * 31 + fid
    right = np.zeros_like(farm)
    down = np.zeros_like(farm)
    right[:-1, :] = cell[:-1, :] != cell[1:, :]
    down[:, :-1] = cell[:, :-1] != cell[:, 1:]
    border = farm & (right | down)
    pair_r = np.zeros(U.shape)
    pair_d = np.zeros(U.shape)
    pair_r[:-1, :] = hash01(seed + 2, np.minimum(cell[:-1, :], cell[1:, :]), np.maximum(cell[:-1, :], cell[1:, :]))
    pair_d[:, :-1] = hash01(seed + 2, np.minimum(cell[:, :-1], cell[:, 1:]), np.maximum(cell[:, :-1], cell[:, 1:]))
    wet = (right & (pair_r < 0.25)) | (down & (pair_d < 0.25))
    ditch = border & wet
    ridge = border & ~ditch
    fallow = farm & (hash01(seed + 3, cell, 7) < 0.15)
    return ditch, ridge, fallow


_FRAMES = {}


def _field_frame(poly):
    """(angle of the long side, origin) of a field polygon, cached per polygon."""
    key = id(poly)
    if key not in _FRAMES:
        r = poly.minimum_rotated_rectangle
        xs, zs = r.exterior.coords.xy
        edges = [((xs[i], zs[i]), (xs[i + 1], zs[i + 1])) for i in range(4)]
        (ax, az), (bx, bz) = max(edges, key=lambda e: (e[1][0] - e[0][0]) ** 2 + (e[1][1] - e[0][1]) ** 2)
        _FRAMES[key] = (float(np.arctan2(bz - az, bx - ax)), float(ax), float(az))
    return _FRAMES[key]


def _centre_line(mask):
    """Pixels on the medial axis of a road mask (approximate)."""
    d = ndi.distance_transform_cdt(mask, metric="chessboard")
    mx = ndi.maximum_filter(d, size=3)
    return mask & (d >= 2) & (d == mx)
