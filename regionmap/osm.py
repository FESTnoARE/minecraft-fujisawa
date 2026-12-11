"""Turn OpenStreetMap features (Overpass `out geom` JSON) into block-space geometry."""

import json
import zlib
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.ops import polygonize, unary_union

UNPAVED = {"unpaved", "dirt", "gravel", "ground", "grass", "earth", "compacted", "fine_gravel", "mud", "sand"}


def _fmix32(h):
    """murmur3 finaliser: every output bit depends on every input bit."""
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


def stable_hash(*parts):
    """Deterministic 32-bit hash. crc32 alone is affine in its input, so neighbouring
    coordinates gave strongly correlated bits (rows of trees in every map): mix it."""
    return _fmix32(zlib.crc32(repr(parts).encode()))


def hash01(seed, x, z):
    """Vectorised hash of integer grid coords -> floats in [0, 1)."""
    h = (np.asarray(x, dtype=np.int64) * 0x27D4EB2D + np.asarray(z, dtype=np.int64) * 0x165667B1 + seed) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x2C1B3C6D) & 0xFFFFFFFF
    h ^= h >> 12
    h = (h * 0x297A2D39) & 0xFFFFFFFF
    h ^= h >> 15
    return h / 4294967296.0


@dataclass
class Road:
    line: LineString
    width: int
    surface: str
    priority: int
    bridge: bool
    tunnel: bool
    osm_id: int
    kind: str = ""
    deck: np.ndarray = None  # per-vertex deck y (bridges only)
    name: str = ""  # OSM ref or name: ways of one named road make one route (roadwidth.py)
    width_m: float = 0.0  # width measured on aerial photos (0 = OSM / default width)


@dataclass
class Building:
    poly: Polygon
    osm_id: int
    tags: dict
    base_y: int = 0
    height: int = 6
    levels: int = 2
    wall: str = "white_concrete"
    roof: str = "deepslate_tiles"
    flat_roof: bool = False
    source: str = "osm"
    part: bool = False  # OSM building:part (a piece of a building with its own height)
    style: str = ""  # buildings.STYLES
    min_y: int = 0  # blocks above base_y where the part starts (min_height)
    roof_shape: str = ""  # flat | gable | hip | pyramid | dome | skillion
    roof_h: int = 0  # roof height in blocks (0 = style default)
    trim: str = ""  # second material (frames, pillars, spandrels)
    glass: str = "glass_pane"


@dataclass
class Structure:
    """Tower, mast, chimney or water tower (OSM man_made), drawn from a template."""
    x: float
    z: float
    radius: float  # footprint radius in blocks (0 = unknown)
    height_m: float
    kind: str  # tower | mast | chimney | water_tower
    construction: str  # lattice | freestanding | concrete | ...
    tags: dict
    osm_id: int
    base_y: int = 0
    height: int = 0  # blocks


@dataclass
class Features:
    roads: list = field(default_factory=list)
    waterways: list = field(default_factory=list)  # (LineString, width, depth)
    water: list = field(default_factory=list)  # Polygon
    water_river: list = field(default_factory=list)  # per water polygon: part of a river (level slopes)?
    water_level: list = field(default_factory=list)  # per water polygon: flat surface y of lakes / ponds
    sea: list = field(default_factory=list)  # Polygon (from coastlines)
    coastlines: list = field(default_factory=list)  # LineString (land on the left)
    landuse: dict = field(default_factory=dict)  # kind -> [Polygon]
    buildings: list = field(default_factory=list)
    towers: list = field(default_factory=list)  # (x, z)
    poles: list = field(default_factory=list)  # (x, z)
    lights: list = field(default_factory=list)  # (x, z)
    benches: list = field(default_factory=list)  # (x, z)
    structures: list = field(default_factory=list)  # Structure
    places: list = field(default_factory=list)  # (x, z, name, kind, rank): place names for the maps (mapview.py)


class Loader:
    def __init__(self, region, params):
        self.region = region
        self.p = params

    def pts(self, geom):
        lat = np.array([p["lat"] for p in geom])
        lon = np.array([p["lon"] for p in geom])
        x, z = self.region.to_block(lat, lon)
        return np.column_stack([x, z])

    def blocks(self, metres, x, z, minimum=1):
        """Metres -> blocks at block position (x, z)."""
        ls = max(float(self.region.local_scale(x, z)), self.region.scale)  # never wider than at true scale
        return max(minimum, int(round(metres / ls)))

    def way_polygon(self, e):
        pts = self.pts(e["geometry"])
        if len(pts) < 4:
            return None
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        return p if not p.is_empty else None

    def relation_polygon(self, e):
        outer, inner = [], []
        for m in e.get("members", []):
            if m.get("type") != "way" or "geometry" not in m:
                continue
            line = LineString(self.pts(m["geometry"]))
            (inner if m.get("role") == "inner" else outer).append(line)
        if not outer:
            return None
        polys = list(polygonize(unary_union(outer)))
        if not polys:
            return None
        shape = unary_union(polys)
        if inner:
            holes = list(polygonize(unary_union(inner)))
            if holes:
                shape = shape.difference(unary_union(holes))
        return shape if not shape.is_empty else None

    def area(self, e, typ, is_area_rel):
        if typ == "way":
            return self.way_polygon(e)
        return self.relation_polygon(e) if is_area_rel else None


def _landuse_kind(t):
    lu, nat, lei, am = t.get("landuse"), t.get("natural"), t.get("leisure"), t.get("amenity")
    if nat == "wood" or lu == "forest":
        return "forest"
    if lu in ("farmland", "paddy", "orchard", "vineyard", "allotments", "plant_nursery"):
        return "orchard" if lu == "orchard" else "farmland"
    if lu in ("meadow", "grass", "village_green", "recreation_ground", "cemetery") or nat in ("grassland", "scrub", "heath"):
        return "grass"
    if lei in ("park", "pitch", "golf_course", "stadium", "track"):
        return "pitch" if lei in ("pitch", "stadium", "track") else "grass"
    if am == "parking" or lu in ("industrial", "retail", "commercial", "railway", "construction"):
        return "paved"
    if lu in ("residential", "farmyard"):
        return "residential"
    if am in ("school", "kindergarten", "hospital", "university"):
        return "paved"
    if nat in ("beach", "sand"):
        return "sand"
    if nat in ("bare_rock", "scree"):
        return "rock"
    return None


def _num(s, lo, hi):
    try:
        return max(lo, min(hi, float(str(s).split()[0].replace(",", "."))))
    except ValueError:
        return None


def add_gsi_buildings(f, footprints, region, params):
    """Add GSI footprints that don't overlap OSM buildings. Pieces cut at vector-tile edges
    are merged back first."""
    from .sources.gsi_buildings import KINDS
    polys = []
    for fp in footprints:
        rings = []
        for ring in fp["rings"]:
            lon = np.array([p[0] for p in ring])
            lat = np.array([p[1] for p in ring])
            x, z = region.to_block(lat, lon)
            rings.append(np.column_stack([x, z]))
        try:
            poly = Polygon(rings[0], rings[1:])
            if not poly.is_valid:
                poly = poly.buffer(0)
        except ValueError:
            continue
        if not poly.is_empty:
            polys.append((poly, fp))
    edge = [(p, fp) for p, fp in polys if fp["edge"]]
    inner = [(p, fp) for p, fp in polys if not fp["edge"]]
    # pieces of one building cut by a tile edge share a boundary segment -> union-find them
    parent = list(range(len(edge)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if edge:
        etree = shapely.STRtree([p for p, _ in edge])
        for i, (p, _) in enumerate(edge):
            for j in etree.query(p.buffer(0.2)):
                if j <= i:
                    continue
                shared = p.buffer(0.2).intersection(edge[j][0].buffer(0.2))
                # a real cut leaves a thin sliver along the common edge, longer than ~1 m
                if not shared.is_empty and shared.length > 2.0 and shared.area < 0.6 * min(p.area, edge[j][0].area):
                    parent[find(i)] = find(int(j))
    groups = {}
    for i in range(len(edge)):
        groups.setdefault(find(i), []).append(i)
    merged = []
    for members in groups.values():
        if len(members) == 1:
            merged.append(edge[members[0]])
            continue
        g = unary_union([edge[i][0].buffer(0.2) for i in members]).buffer(-0.2)
        src = edge[max(members, key=lambda i: edge[i][0].area)][1]
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon" and not part.is_empty:
                merged.append((part, {**src, "id": src["id"] + ":m"}))
    # 1:25,000 source data draws dense houses as one "generalised building" block: split large
    # blocks into house-sized lots along their long axis instead of one huge building.
    items = []
    for poly, fp in inner + merged:
        c = poly.representative_point()
        ls = float(region.local_scale(c.x, c.y))
        if fp.get("code") == 3101 and poly.area * ls * ls > 1200:
            items += [(h, {**fp, "id": f"{fp['id']}:h{k}", "code": 3101, "house": True})
                      for k, h in enumerate(_split_block(poly, ls, fp["id"]))]
        else:
            items.append((poly, fp))
    tree = shapely.STRtree([b.poly for b in f.buildings]) if f.buildings else None
    added = 0
    for poly, fp in items:
        if poly.area < 6 / region.scale ** 2:
            continue
        if tree is not None:
            clash = False
            for i in tree.query(poly):
                inter = poly.intersection(f.buildings[i].poly).area
                if inter > 0.3 * min(poly.area, f.buildings[i].poly.area):
                    clash = True
                    break
            if clash:
                continue
        kind, levels = KINDS.get(fp.get("code"), ("yes", None))
        if fp.get("house"):
            kind = "house"
        tags = {"building": kind, "source": "GSI"}
        if levels:
            tags["building:levels"] = str(levels)
        polys_out = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
        for p in polys_out:
            f.buildings.append(Building(p, stable_hash(fp["id"]) & 0x7FFFFFFF, tags, source="gsi"))
            added += 1
    return added


def _split_block(poly, ls, key):
    """House footprints (~9 x 10 m with gaps) filling a block polygon, aligned to its long axis."""
    from shapely import affinity
    mrr = poly.minimum_rotated_rectangle
    xs, ys = mrr.exterior.coords.xy
    edges = [((xs[i], ys[i]), (xs[i + 1], ys[i + 1])) for i in range(4)]
    (ax, ay), (bx, by) = max(edges, key=lambda e: (e[1][0] - e[0][0]) ** 2 + (e[1][1] - e[0][1]) ** 2)
    ang = np.degrees(np.arctan2(by - ay, bx - ax))
    c = poly.centroid
    flat = affinity.rotate(poly, -ang, origin=c)  # long axis along x
    inner = flat.buffer(-1.5 / ls)
    if inner.is_empty:
        return [poly]
    x0, z0, x1, z1 = flat.bounds
    lot_w, lot_d = 13.0 / ls, 14.0 / ls
    out = []
    z = z0
    row = 0
    while z + lot_d <= z1 + 1e-9:
        x = x0 + (row % 2) * lot_w * 0.3
        while x + lot_w <= x1 + 1e-9:
            h = stable_hash(key, round(x, 1), round(z, 1))
            if h % 10 < 8:  # some empty lots / gardens
                w = (8 + h % 3) / ls
                d = (9 + (h >> 4) % 3) / ls
                cx, cz = x + lot_w / 2, z + lot_d / 2
                house = box(cx - w / 2, cz - d / 2, cx + w / 2, cz + d / 2)
                if inner.contains(house):
                    out.append(affinity.rotate(house, ang, origin=c))
            x += lot_w
        z += lot_d
        row += 1
    return out or [poly]


def load(data, region, params):
    """`data`: Overpass JSON dict (or a path). Returns Features in block space."""
    if not isinstance(data, dict):
        data = json.load(open(data, encoding="utf-8"))
    L = Loader(region, params)
    feat = params["features"]
    f = Features()
    seen = set()
    for e in data["elements"]:
        key = (e["type"], e["id"])
        if key in seen:  # merged downloads can repeat elements
            continue
        seen.add(key)
        t = e.get("tags", {})
        typ = e["type"]
        if typ == "node":
            if t.get("man_made") in STRUCTURE_KINDS and params["objects"].get("structures", {"on": True})["on"]:
                x, z = region.to_block(e["lat"], e["lon"])
                f.structures.append(_structure(t, float(x), float(z), 0.0, e["id"], region))
                continue
            if t.get("power") == "tower":
                x, z = region.to_block(e["lat"], e["lon"])
                f.towers.append((float(x), float(z)))
            elif t.get("amenity") == "bench":
                x, z = region.to_block(e["lat"], e["lon"])
                f.benches.append((float(x), float(z)))
            continue

        is_area_rel = typ == "relation" and t.get("type") in ("multipolygon", None)
        if typ == "way" and "geometry" not in e:
            continue

        mm = t.get("man_made")
        if mm in STRUCTURE_KINDS and "building:part" not in t:
            if not params["objects"].get("structures", {"on": True})["on"]:
                continue
            poly = L.area(e, typ, is_area_rel)
            if poly is not None and not poly.is_empty:
                c = poly.centroid
                f.structures.append(_structure(t, c.x, c.y, (poly.area / np.pi) ** 0.5, e["id"], region))
            continue

        if "building" in t or "building:part" in t:
            if not feat["buildings"]:
                continue
            poly = L.area(e, typ, is_area_rel)
            if poly is None:
                continue
            part = "building:part" in t and "building" not in t
            for p in (poly.geoms if isinstance(poly, MultiPolygon) else [poly]):
                if p.area >= 6 / region.scale ** 2:
                    f.buildings.append(Building(p, e["id"], t, part=part))
            continue

        hw = t.get("highway")
        if typ == "way" and hw in params["roads"] and t.get("area") != "yes":
            if not feat["roads"]:
                continue
            width_m, surf, prio = params["roads"][hw]
            if "width" in t:
                w = _num(t["width"], 1, 20)
                if w:
                    width_m = round(w)
            if t.get("surface") in UNPAVED:
                surf = "gravel" if "gravel" in t.get("surface", "") else "dirt"
            line = LineString(L.pts(e["geometry"]))
            if line.length > 0:
                c = line.interpolate(0.5, normalized=True)
                # covered=yes / tunnel=building_passage: under a building, not drawn on the ground
                under = t.get("tunnel") not in (None, "no") or t.get("covered") not in (None, "no")
                f.roads.append(Road(line, L.blocks(width_m, c.x, c.y), surf, prio,
                                    t.get("bridge") not in (None, "no"), under, e["id"], hw,
                                    name=t.get("ref") or t.get("name") or ""))
            continue

        if t.get("natural") == "coastline" and typ == "way":
            f.coastlines.append(LineString(L.pts(e["geometry"])))
            continue

        ww = t.get("waterway")
        if typ == "way" and ww in params["waterways"] and t.get("tunnel") in (None, "no"):
            if not feat["water"]:
                continue
            width_m, depth = params["waterways"][ww]
            if "width" in t:
                w = _num(t["width"], 1, 40)
                if w:
                    width_m = round(w)
            line = LineString(L.pts(e["geometry"]))
            c = line.interpolate(0.5, normalized=True)
            f.waterways.append((line, L.blocks(width_m, c.x, c.y), depth))
            continue

        if t.get("natural") == "water" or ww == "riverbank" or t.get("landuse") in ("reservoir", "basin"):
            if not feat["water"]:
                continue
            poly = L.area(e, typ, is_area_rel)
            if poly is not None:
                f.water.append(poly)
                f.water_river.append(ww == "riverbank" or t.get("water") in ("river", "canal", "stream", "rapids"))
            continue

        kind = _landuse_kind(t)
        if kind:
            if kind == "forest" and not feat["forest"] or kind == "farmland" and not feat["farmland"]:
                continue
            poly = L.area(e, typ, is_area_rel)
            if poly is not None:
                f.landuse.setdefault(kind, []).append(poly)

    _make_poles(f, L, params)
    _make_lights(f, L, params)
    return f


STRUCTURE_KINDS = {"tower": "tower", "mast": "mast", "communications_tower": "tower", "chimney": "chimney",
                   "water_tower": "water_tower"}
DEFAULT_STRUCTURE_M = {"tower": 30, "mast": 60, "chimney": 40, "water_tower": 20}


def _structure(t, x, z, radius, osm_id, region):
    kind = STRUCTURE_KINDS[t["man_made"]]
    h = _num(t["height"], 2, 1000) if "height" in t else None
    if h is None and kind == "tower" and t.get("tower:type") == "communication":
        h = 120.0
    ls = float(region.local_scale(x, z))
    diameter = _num(t["diameter"], 0.5, 200) if "diameter" in t else None
    r = radius or ((diameter / 2 / ls) if diameter else 0.0)
    return Structure(x, z, r, h or DEFAULT_STRUCTURE_M[kind], kind,
                     t.get("tower:construction", t.get("construction", "")), dict(t), osm_id)


def _along(r, spacing, offset_fn, side, out):
    L = r.line.length
    d = spacing / 2
    while d < L:
        p = r.line.interpolate(d)
        q = r.line.interpolate(min(L, d + 1.0))
        dx, dz = q.x - p.x, q.y - p.y
        n = (dx * dx + dz * dz) ** 0.5 or 1.0
        off = offset_fn(r)
        out.append((p.x - dz / n * off * side, p.y + dx / n * off * side))
        d += spacing


def _make_poles(f, L, params):
    """Utility poles (電柱) along ordinary roads, offset to the road side."""
    o = params["objects"]["poles"]
    if not o["on"]:
        return
    for r in f.roads:
        if r.priority < 3 or r.bridge or r.tunnel:
            continue
        c = r.line.interpolate(0.5, normalized=True)
        spacing = o["spacing_m"] / float(L.region.local_scale(c.x, c.y))
        side = 1 if stable_hash("side", r.osm_id) & 1 else -1
        _along(r, spacing, lambda r: r.width / 2 + 1.5, side, f.poles)


def _make_lights(f, L, params):
    """Street lights on the opposite side of main roads."""
    o = params["objects"]["street_lights"]
    if not o["on"]:
        return
    for r in f.roads:
        if r.priority < 5 or r.bridge or r.tunnel:
            continue
        c = r.line.interpolate(0.5, normalized=True)
        spacing = o["spacing_m"] / float(L.region.local_scale(c.x, c.y))
        side = -1 if stable_hash("side", r.osm_id) & 1 else 1
        _along(r, spacing, lambda r: r.width / 2 + 1.0, side, f.lights)


def finish(f, region, params, ground_y_at):
    """Fill in per-feature heights. `ground_y_at(x, z)` -> float y arrays."""
    from . import buildings
    buildings.plan(f, region, params, ground_y_at)

    # Bridge decks: interpolate between the ground at both ends.
    for r in f.roads:
        if not r.bridge:
            continue
        coords = np.array(r.line.coords)
        Ln = r.line.length
        ends = []
        for d in (0.0, Ln):
            p = r.line.interpolate(d)
            ends.append(float(np.nanmax(ground_y_at(np.array([p.x]), np.array([p.y])))))
        dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(coords, axis=0).T))])
        r.deck = np.round(ends[0] + (ends[1] - ends[0]) * dist / max(Ln, 1e-6)).astype(int)

    _water_levels(f, ground_y_at)
    if region.mode == "area":  # landmark maps make the sea per landmark (load_landmarks)
        _make_sea(f, region)


def _water_levels(f, ground_y_at):
    """Lakes and ponds get one flat surface (a low percentile of the ground over the polygon), so
    the DEM's small bumps do not show as 1-block terraces on the water. Rivers keep a sloping level."""
    rivers = list(getattr(f, "water_river", [])) + [False] * (len(f.water) - len(getattr(f, "water_river", [])))
    f.water_river = rivers[:len(f.water)]
    f.water_level = []
    for poly, river in zip(f.water, f.water_river):
        if river:
            f.water_level.append(None)
            continue
        x0, z0, x1, z1 = poly.bounds
        n = 12
        X, Z = np.meshgrid(np.linspace(x0, x1, n), np.linspace(z0, z1, n), indexing="ij")
        inside = shapely.contains_xy(poly, X.ravel(), Z.ravel())
        pts = np.column_stack([X.ravel()[inside], Z.ravel()[inside]])
        ring = np.asarray(poly.exterior.coords if poly.geom_type == "Polygon" else
                          max(poly.geoms, key=lambda g: g.area).exterior.coords)
        ring = ring[:: max(1, len(ring) // 40)]
        c = poly.representative_point()
        pts = np.vstack([pts, ring, [[c.x, c.y]]])
        gy = ground_y_at(pts[:, 0], pts[:, 1])
        f.water_level.append(int(np.floor(np.nanpercentile(gy, 10))))


def _make_sea(f, region):
    """Sea polygons from coastlines: split the region box by the coastlines and keep the
    pieces that lie on the right-hand side of a coastline (OSM: land is on the left)."""
    if not f.coastlines:
        return
    frame = box(region.X0 - 64, region.Z0 - 64, region.X1 + 64, region.Z1 + 64)
    merged = unary_union([frame.boundary] + f.coastlines)
    pieces = [p for p in polygonize(merged) if p.within(frame.buffer(1))]
    for piece in pieces:
        pt = piece.representative_point()
        best, side = None, 0
        for line in f.coastlines:
            d = line.distance(pt)
            if best is None or d < best:
                best = d
                s = line.project(pt)
                a = line.interpolate(max(0, s - 0.5))
                b = line.interpolate(min(line.length, s + 0.5))
                # z grows south, so "left" in map terms is a negative cross product here
                side = (b.x - a.x) * (pt.y - a.y) - (b.y - a.y) * (pt.x - a.x)
        if side > 0:
            f.sea.append(piece)


def load_landmarks(datasets, region, params, footprints=None, log=None):
    """Landmark map: load each landmark's data in its own frame, cut it to the landmark."""
    from . import landmap
    fvs = []
    for k, (v, terr) in enumerate(zip(region.views(), region.territories())):
        fv = load(datasets[k], v, params)
        if footprints is not None:
            add_gsi_buildings(fv, footprints[k], v, params)
        _make_sea(fv, v)
        fvs.append(landmap.clip_features(fv, terr))
    if region.overlaps():
        nr, nw = landmap.stitch(fvs, region, params)
        if log:
            log(f"overlaps: {len(region.overlaps())}, joined roads {nr}, rivers {nw}")
    f = Features()
    for fv in fvs:
        landmap.merge_features(f, fv)
    return f


class Index:
    """Spatial index of features for fast per-tile queries."""

    def __init__(self, f):
        self.f = f
        self._trees = {}

        def mk(name, geoms):
            self._trees[name] = (shapely.STRtree(geoms) if geoms else None, geoms)

        mk("roads", [r.line.buffer(r.width / 2 + 2).envelope for r in f.roads])
        mk("waterways", [w[0].buffer(w[1] / 2 + 2).envelope for w in f.waterways])
        mk("water", f.water)
        mk("sea", f.sea)
        mk("buildings", [b.poly for b in f.buildings])
        for k, v in f.landuse.items():
            mk("lu_" + k, v)

    def query(self, name, x0, z0, x1, z1):
        tree, geoms = self._trees.get(name, (None, []))
        if tree is None:
            return []
        return list(tree.query(box(x0, z0, x1, z1)))
