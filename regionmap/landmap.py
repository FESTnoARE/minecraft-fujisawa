"""Landmark map: only the landmarks are real. They are laid out close together and joined by
synthesised terrain and connecting roads.

  * Each landmark keeps true scale and a north-up frame (its own transverse Mercator), so its
    block area is an exact translation of the real place.
  * Layout: the real directions between neighbouring landmarks are kept, but the distance
    between them is replaced by a fixed gap (gap_m). Landmarks closer than the gap in reality
    are merged into one area. Neighbours = relative neighbourhood graph of the real centres.
  * Elevation between landmarks: a smooth surface that interpolates the landmarks' terrain
    (pull-push over a coarse global grid) plus fractal noise scaled by the local relief. Real
    terrain fades into it over `blend` blocks around each landmark.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .region import TILE, Landmark, VerticalMap, _Tiled, check_bbox

SEA_E = -6.0  # elevation used for "no data" (sea) around landmarks: low enough to become sea
MIN_GAP_BLOCKS = 32


def _tmerc(lat0, lon0):
    from pyproj import Transformer
    crs = f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
    return (Transformer.from_crs("EPSG:4326", crs, always_xy=True),
            Transformer.from_crs(crs, "EPSG:4326", always_xy=True))


@dataclass
class View:
    """One landmark (or a merged group) as a Region-like object: block = translated metres."""

    name: str
    bbox: tuple
    scale: float
    vertical: VerticalMap
    x0: int = 0
    z0: int = 0

    mode = "view"
    landmarks = ()

    def __post_init__(self):
        s, w, n, e = self.bbox
        self._fwd, self._inv = _tmerc((s + n) / 2, (w + e) / 2)
        lat = np.array([s, s, n, n, s, n, (s + n) / 2, (s + n) / 2])
        lon = np.array([w, e, w, e, (w + e) / 2, (w + e) / 2, w, e])
        mx, mz = self._project(lat, lon)
        self.mx0, self.mz0 = float(mx.min()), float(mz.min())
        self.w = max(1, int(math.ceil((mx.max() - self.mx0) / self.scale)))
        self.h = max(1, int(math.ceil((mz.max() - self.mz0) / self.scale)))

    def _project(self, lat, lon):
        e, n = self._fwd.transform(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
        return np.asarray(e), -np.asarray(n)

    # Region-like interface (used by the OSM / building loaders)
    @property
    def X0(self):
        return self.x0

    @property
    def Z0(self):
        return self.z0

    @property
    def X1(self):
        return self.x0 + self.w

    @property
    def Z1(self):
        return self.z0 + self.h

    def to_block(self, lat, lon):
        mx, mz = self._project(lat, lon)
        return self.x0 + (mx - self.mx0) / self.scale, self.z0 + (mz - self.mz0) / self.scale

    def to_latlon(self, x, z):
        mx = (np.asarray(x, dtype=np.float64) - self.x0) * self.scale + self.mx0
        mz = (np.asarray(z, dtype=np.float64) - self.z0) * self.scale + self.mz0
        lon, lat = self._inv.transform(mx, -mz)
        return np.asarray(lat), np.asarray(lon)

    def local_scale(self, x, z):
        return np.full(np.shape(x), self.scale, dtype=np.float64)

    def dist(self, x, z):
        """Distance in blocks from (x, z) to this view's rectangle (0 inside)."""
        dx = np.maximum(np.maximum(self.X0 - x, x - self.X1), 0.0)
        dz = np.maximum(np.maximum(self.Z0 - z, z - self.Z1), 0.0)
        return np.hypot(dx, dz)

    def depth(self, x, z):
        """Distance in blocks from (x, z) to this view's edge, inside (0 outside)."""
        d = np.minimum(np.minimum(x - self.X0, self.X1 - x), np.minimum(z - self.Z0, self.Z1 - z))
        return np.maximum(d, 0.0)

    def rect(self):
        return (self.X0, self.Z0, self.X1, self.Z1)


def _rect_gap(a, b):
    """Gaps between two rectangles (x0, z0, x1, z1) along x and z (negative = overlap)."""
    return max(a[0] - b[2], b[0] - a[2]), max(a[1] - b[3], b[1] - a[3])


def _neighbours(c):
    """Relative neighbourhood graph of points c (n x 2): connected, no edges 'through' a third point."""
    n = len(c)
    d = np.hypot(*(c[:, None, :] - c[None, :, :]).transpose(2, 0, 1))
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if not any(max(d[i, k], d[j, k]) < d[i, j] - 1e-9 for k in range(n) if k not in (i, j)):
                out.append((i, j))
    return out


def layout(sizes, centres, gap, overlap=0.0):
    """Place rectangles (w, h) near `centres` (blocks, real geometry): neighbours keep their
    direction and end up `gap` apart - or, with overlap > 0 (fraction), overlapping by that
    fraction of the smaller one along the axis that separates them. Other pairs stay `gap`
    apart. Returns (n x 2) rectangle centres and the neighbour pairs."""
    n = len(sizes)
    sizes = np.asarray(sizes, dtype=np.float64)
    c = np.asarray(centres, dtype=np.float64)
    if n == 1:
        return np.zeros((1, 2)), []
    edges = _neighbours(c)
    linked = set(edges)

    def sep(i, j):  # wanted distance between the edges, per axis (negative = overlap)
        if overlap > 0 and (min(i, j), max(i, j)) in linked:
            return -overlap * np.minimum(sizes[i], sizes[j])
        return np.array([gap, gap], dtype=np.float64)

    rows, rhs = [], []
    for i, j in edges:
        v = c[j] - c[i]
        dist = float(np.hypot(*v)) or 1.0
        u = v / dist
        need = []
        sp = sep(i, j)
        for k in (0, 1):  # centre distance along u at which the rectangles are sep apart on axis k
            half = (sizes[i, k] + sizes[j, k]) / 2 + sp[k]
            if abs(u[k]) > 1e-9:
                need.append(half / abs(u[k]))
        t = min(min(need), dist)
        row = np.zeros(n)
        row[i], row[j] = -1.0, 1.0
        rows.append(row)
        rhs.append(u * t)
    row = np.zeros(n)
    row[0] = 1.0  # fix the first landmark at the origin
    rows.append(row)
    rhs.append(np.zeros(2))
    A, B = np.array(rows), np.array(rhs)
    p = np.linalg.lstsq(A, B, rcond=None)[0]
    # remove overlaps that cycles in the graph can leave: push apart along the cheaper axis
    for _ in range(500):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                d = p[j] - p[i]
                need = (sizes[i] + sizes[j]) / 2 + sep(i, j) - np.abs(d)
                if need[0] > 1e-6 and need[1] > 1e-6:
                    k = 0 if need[0] <= need[1] else 1
                    sgn = np.sign(d[k]) or np.sign(c[j, k] - c[i, k]) or 1.0
                    p[i, k] -= sgn * need[k] / 2
                    p[j, k] += sgn * need[k] / 2
                    moved = True
        if not moved:
            break
    return p, edges


class LandmarkRegion(_Tiled):
    mode = "landmarks"
    MAX_LANDMARKS = 24
    MAX_SIDE_KM = 500
    projection = "tmerc"
    compress = 1.0

    MAX_OVERLAP_PCT = 50

    def __init__(self, landmarks, scale=1.0, gap_m=300.0, blend_m=100.0, vertical=None, overlap_pct=0.0):
        if not landmarks:
            raise ValueError("ランドマークを 1 つ以上指定してください")
        if len(landmarks) > self.MAX_LANDMARKS:
            raise ValueError(f"ランドマークは {self.MAX_LANDMARKS} か所までです")
        if not (0.1 - 1e-9 <= scale <= 1000):
            raise ValueError("縮尺は 0.1〜1000 m/ブロックにしてください")
        for lm in landmarks:
            check_bbox(lm.bbox, self.MAX_SIDE_KM)
        self.landmarks = list(landmarks)
        self.scale = float(scale)
        self.gap_m = float(gap_m)
        self.blend_m = float(blend_m)
        self.overlap_pct = float(overlap_pct)
        if not (0 <= self.overlap_pct <= self.MAX_OVERLAP_PCT):
            raise ValueError(f"重なりは 0〜{self.MAX_OVERLAP_PCT} % にしてください")
        self.vertical = vertical or VerticalMap()
        self.gap = max(MIN_GAP_BLOCKS, int(round(self.gap_m / self.scale)))
        self.blend = min(self.blend_m / self.scale, self.gap / 2)

        s = min(l.bbox[0] for l in landmarks)
        w = min(l.bbox[1] for l in landmarks)
        n = max(l.bbox[2] for l in landmarks)
        e = max(l.bbox[3] for l in landmarks)
        self.bbox = (s, w, n, e)
        self.origin = ((s + n) / 2, (w + e) / 2)

        # real geometry on an azimuthal equidistant plane (directions and distances, worldwide)
        from pyproj import Transformer
        lat0, lon0 = self.origin
        aeqd = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +units=m +ellps=WGS84",
                                    always_xy=True)

        def real_rect(bb):
            ls, lw, ln, le = bb
            lat = np.array([ls, ls, ln, ln, (ls + ln) / 2, (ls + ln) / 2, ls, ln])
            lon = np.array([lw, le, lw, le, lw, le, (lw + le) / 2, (lw + le) / 2])
            x, y = aeqd.transform(lon, lat)
            return (float(np.min(x)), float(-np.max(y)), float(np.max(x)), float(-np.min(y)))

        # landmarks closer than the gap in reality become one area (the real land between them stays)
        groups = [{"names": [l.name], "bbox": tuple(l.bbox), "rect": real_rect(l.bbox)} for l in landmarks]
        merged = True
        while merged and len(groups) > 1:
            merged = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    gx, gz = _rect_gap(groups[i]["rect"], groups[j]["rect"])
                    if math.hypot(max(gx, 0), max(gz, 0)) < self.gap_m:
                        a, b = groups[i], groups.pop(j)
                        bb = (min(a["bbox"][0], b["bbox"][0]), min(a["bbox"][1], b["bbox"][1]),
                              max(a["bbox"][2], b["bbox"][2]), max(a["bbox"][3], b["bbox"][3]))
                        check_bbox(bb, self.MAX_SIDE_KM)
                        groups[i] = {"names": a["names"] + b["names"], "bbox": bb, "rect": real_rect(bb)}
                        merged = True
                        break
                if merged:
                    break
        self.groups = [g["names"] for g in groups]
        self._views = [View("・".join(g["names"]), g["bbox"], self.scale, self.vertical) for g in groups]
        sizes = [(v.w, v.h) for v in self._views]
        centres = [((g["rect"][0] + g["rect"][2]) / 2 / self.scale, (g["rect"][1] + g["rect"][3]) / 2 / self.scale)
                   for g in groups]
        pos, self.links = layout(sizes, centres, self.gap, self.overlap_pct / 100.0)
        for v, p in zip(self._views, pos):
            v.x0 = int(round(p[0] - v.w / 2))
            v.z0 = int(round(p[1] - v.h / 2))
        border = max(self.gap // 2, int(math.ceil(self.blend)), 16)
        self.X0 = int(math.floor((min(v.X0 for v in self._views) - border) / TILE) * TILE)
        self.Z0 = int(math.floor((min(v.Z0 for v in self._views) - border) / TILE) * TILE)
        self.X1 = int(math.ceil((max(v.X1 for v in self._views) + border) / TILE) * TILE)
        self.Z1 = int(math.ceil((max(v.Z1 for v in self._views) + border) / TILE) * TILE)
        self._territories = None

    # ------------------------------------------------------------ Region interface
    def views(self):
        return self._views

    def fetch_boxes(self):
        return [v.bbox for v in self._views]

    def _pick_latlon(self, lat, lon):
        """Index of the view whose lat/lon box is nearest to each point (0 inside)."""
        lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        best = np.full(lat.shape, np.inf)
        idx = np.zeros(lat.shape, dtype=np.int64)
        for k, v in enumerate(self._views):
            s, w, n, e = v.bbox
            dy = np.maximum(np.maximum(s - lat, lat - n), 0)
            dx = np.maximum(np.maximum(w - lon, lon - e), 0) * np.cos(np.radians(lat))
            d = np.hypot(dx, dy)
            better = d < best
            idx[better], best[better] = k, d[better]
        return idx

    def _pick_block(self, x, z):
        best = np.full(np.shape(x), np.inf)
        idx = np.zeros(np.shape(x), dtype=np.int64)
        for k, v in enumerate(self._views):
            d = v.dist(x, z)
            better = d < best
            idx[better], best[better] = k, d[better]
        return idx

    def to_block(self, lat, lon):
        lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        idx = self._pick_latlon(lat, lon)
        x, z = np.zeros(lat.shape), np.zeros(lat.shape)
        for k, v in enumerate(self._views):
            sel = idx == k
            if sel.any():
                x[sel], z[sel] = v.to_block(lat[sel], lon[sel])
        return x, z

    def to_latlon(self, x, z):
        x, z = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64))
        idx = self._pick_block(x, z)
        lat, lon = np.zeros(x.shape), np.zeros(x.shape)
        for k, v in enumerate(self._views):
            sel = idx == k
            if sel.any():
                lat[sel], lon[sel] = v.to_latlon(x[sel], z[sel])
        return lat, lon

    def local_scale(self, x, z):
        return np.full(np.shape(x), self.scale, dtype=np.float64)

    def compression_factor(self, x, z):
        return np.ones(np.shape(x))

    def inside(self, x, z):
        """True where (x, z) lies in a landmark's rectangle."""
        out = np.zeros(np.broadcast(x, z).shape, dtype=bool)
        for v in self._views:
            out |= (x >= v.X0) & (x < v.X1) & (z >= v.Z0) & (z < v.Z1)
        return out

    def overlaps(self):
        """Pairs (i, j, overlap rect) of laid-out landmarks that overlap."""
        out = []
        vs = self._views
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                a, b = vs[i].rect(), vs[j].rect()
                o = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
                if o[2] - o[0] > 0.5 and o[3] - o[1] > 0.5:
                    out.append((i, j, o))
        return out

    def seams(self):
        """For each overlap: (i, j, seam) where the territories of i and j touch (the middle
        line of the overlap plus the edge pieces around it)."""
        terr = self.territories()
        out = []
        for i, j, _ in self.overlaps():
            seam = terr[i].boundary.intersection(terr[j].boundary)
            if not seam.is_empty and seam.length > 0:
                out.append((i, j, seam))
        return out

    def territories(self):
        """Polygon owned by each landmark: its rectangle minus the far halves of its overlaps."""
        if self._territories is None:
            from shapely.geometry import box
            vs = self._views
            terr = [box(*v.rect()) for v in vs]
            for i, j, (x0, z0, x1, z1) in self.overlaps():
                ci = ((vs[i].X0 + vs[i].X1) / 2, (vs[i].Z0 + vs[i].Z1) / 2)
                if x1 - x0 <= z1 - z0:
                    m = (x0 + x1) / 2
                    lo, hi = box(x0, z0, m, z1), box(m, z0, x1, z1)
                    i_low = ci[0] < m
                else:
                    m = (z0 + z1) / 2
                    lo, hi = box(x0, z0, x1, m), box(x0, m, x1, z1)
                    i_low = ci[1] < m
                terr[i] = terr[i].difference(hi if i_low else lo)
                terr[j] = terr[j].difference(lo if i_low else hi)
            self._territories = terr
        return self._territories

    def default_spawn(self):
        v = self._views[0]
        return (v.X0 + v.X1) / 2, (v.Z0 + v.Z1) / 2

    def layout_dict(self):
        return {"bounds": [self.X0, self.Z0, self.X1, self.Z1], "gap": self.gap, "blend": round(self.blend, 1),
                "overlap_pct": self.overlap_pct, "overlaps": [[i, j] for i, j, _ in self.overlaps()],
                "rects": [{"name": v.name, "x0": v.X0, "z0": v.Z0, "x1": v.X1, "z1": v.Z1, "bbox": list(v.bbox)}
                          for v in self._views],
                "links": [list(l) for l in self.links],
                "merged": [g for g in self.groups if len(g) > 1]}

    def coord_key(self):
        return {"mode": "landmarks", "scale": round(self.scale, 9), "gap_m": round(self.gap_m, 6),
                "blend_m": round(self.blend_m, 6), "overlap_pct": round(self.overlap_pct, 6),
                "landmarks": self.to_dict()["landmarks"],
                "vertical": self.vertical.to_dict()}

    def to_dict(self):
        return {"mode": "landmarks", "bbox": list(self.bbox), "scale": self.scale, "projection": "tmerc",
                "origin": list(self.origin), "gap_m": self.gap_m, "blend_m": self.blend_m, "compress": 1.0,
                "overlap_pct": self.overlap_pct,
                "landmarks": [{"name": l.name, "bbox": list(l.bbox)} for l in self.landmarks],
                "vertical": self.vertical.to_dict()}

    @classmethod
    def from_dict(cls, d):
        v = d.get("vertical")
        return cls([Landmark(l.get("name", ""), tuple(l["bbox"])) for l in d.get("landmarks", [])],
                   scale=float(d.get("scale", 1.0)), gap_m=float(d.get("gap_m", 300.0)),
                   blend_m=float(d.get("blend_m", 100.0)), overlap_pct=float(d.get("overlap_pct", 0.0)),
                   vertical=VerticalMap(**v) if isinstance(v, dict) else VerticalMap())

    # ------------------------------------------------------------ elevation
    def real_mix(self, x, z, dem, sample_slope=0.0, holes=None):
        """Real terrain around the landmarks: (weight 0..1, elevation[, slope]).
        weight = 1 inside any landmark, fading to 0 over `blend` outside. Where landmarks
        overlap (or their fades meet) the one whose inside is deeper wins, with a smooth
        cross-fade around the seam."""
        acc = np.zeros(x.shape)
        msum = np.zeros(x.shape)
        keep = np.ones(x.shape)  # prod(1 - outer weight)
        sacc = np.zeros(x.shape) if sample_slope else None
        b = self.blend
        for v in self._views:
            d = v.dist(x, z)
            if b > 0:
                t = np.clip(1.0 - d / b, 0.0, 1.0)
                w = t * t * (3 - 2 * t)
            else:
                w = (d <= 0).astype(np.float64)
            sel = w > 0
            if not sel.any():
                continue
            xs, zs = x[sel], z[sel]
            if sample_slope:
                lat, lon = v.to_latlon(np.concatenate([xs, xs + sample_slope, xs]),
                                       np.concatenate([zs, zs, zs + sample_slope]))
                e3 = np.asarray(dem.sample(lat, lon), dtype=np.float64).reshape(3, -1)
                e = e3[0]
                g = np.hypot(e3[1] - e, e3[2] - e) / (sample_slope * self.scale)
            else:
                lat, lon = v.to_latlon(xs, zs)
                e = np.asarray(dem.sample(lat, lon), dtype=np.float64)
            hole = np.isnan(e)
            sea_like = hole | (e <= 0.05)  # no data, or the 0 m some sources give the sea
            if hole.any():  # inside: like the area map (base level); outside: sea
                e = np.where(hole, np.where(d[sel] <= 0, self.vertical.base_elev, SEA_E), e)
            m = w[sel] * (1.0 + v.depth(xs, zs)) ** 3  # deeper inside -> dominates
            if holes is not None:  # share of "no elevation data" (= sea), inside and outside
                holes[sel] += m * sea_like
            acc[sel] += m * e
            msum[sel] += m
            keep[sel] *= 1.0 - w[sel]
            if sample_slope:
                sacc[sel] += m * np.where(np.isfinite(g), g, 0.0)
        ok = msum > 0
        acc[ok] /= msum[ok]
        if holes is not None:
            holes[ok] /= msum[ok]
        weight = 1.0 - keep
        if sample_slope:
            sacc[ok] /= msum[ok]
            return weight, acc, sacc
        return weight, acc

    def elevation(self, xs, zs, dem, field=None, relief=1.0):
        """Elevation (m) at block coords: real terrain in the landmarks, fading into the
        synthesised surface around them."""
        x, z = np.broadcast_arrays(np.asarray(xs, dtype=np.float64), np.asarray(zs, dtype=np.float64))
        w, e = self.real_mix(x, z, dem)
        rest = w < 1
        if rest.any():
            syn = synth(field, x[rest], z[rest], self.scale, relief) if field else self.vertical.base_elev
            e[rest] = w[rest] * e[rest] + (1.0 - w[rest]) * syn
        return e


# ---------------------------------------------------------------- synthesised terrain
def _hash01(i, j, seed):
    h = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    return h / 2147483648.0 - 1.0


def _vnoise(u, v, seed):
    iu, iv = np.floor(u), np.floor(v)
    fu, fv = u - iu, v - iv
    su, sv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    a, b = _hash01(iu, iv, seed), _hash01(iu + 1, iv, seed)
    c, d = _hash01(iu, iv + 1, seed), _hash01(iu + 1, iv + 1, seed)
    return (a + (b - a) * su) * (1 - sv) + (c + (d - c) * su) * sv


# wavelength (m), weight: hills of a few hundred metres dominate, like real low mountains
OCTAVES = ((600.0, 1.0), (300.0, 0.8), (150.0, 0.5), (75.0, 0.25), (36.0, 0.1))
SLOPE_PER_UNIT = 0.00228  # measured mean |gradient| (per metre) of fbm() at 1 m/block


def fbm(x, z, scale, seed=7):
    """Fractal value noise in world block coords (deterministic, about -1..1, std ~0.3)."""
    out = np.zeros(np.shape(x))
    tot = 0.0
    for k, (lam, a) in enumerate(OCTAVES):
        cell = max(6.0, lam / scale)
        out += a * _vnoise(np.asarray(x) / cell, np.asarray(z) / cell, seed + k)
        tot += a
    return out / tot


def synth(field, x, z, scale, relief=1.0):
    """Synthesised elevation: interpolated base + noise whose mean slope matches the landmarks'."""
    fx = (np.asarray(x) - field["x0"]) / field["step"] - 0.5
    fz = (np.asarray(z) - field["z0"]) / field["step"] - 0.5
    base = ndi.map_coordinates(field["base"], [fx, fz], order=1, mode="nearest")
    slope = ndi.map_coordinates(field["slope"], [fx, fz], order=1, mode="nearest")
    e = base + slope / SLOPE_PER_UNIT * relief * fbm(x, z, scale)
    e = np.clip(e, field["lo"] - 10.0, field["hi"])
    if "sea" in field:  # the sea next to coastal landmarks goes on, with a wandering coastline
        s = ndi.map_coordinates(field["sea"], [fx, fz], order=1, mode="nearest")
        t = s + 0.35 * fbm(x, z, scale, seed=21) / 0.22 * 0.3
        q = np.clip((t - 0.45) / 0.1, 0.0, 1.0)
        q = q * q * (3 - 2 * q)
        e = np.where(e > SEA_E, e - q * (e - SEA_E), e)
    return e


def pull_push(val, w):
    """Fill where w == 0 with a smooth interpolation of the known values (w in 0..1)."""
    if min(val.shape) <= 2 or w.min() >= 1.0:
        return np.where(w > 0, val, float(np.sum(val * w) / max(np.sum(w), 1e-9)))
    h, wd = val.shape
    ph, pw = h % 2, wd % 2
    v = np.pad(val * w, ((0, ph), (0, pw)))
    ww = np.pad(w, ((0, ph), (0, pw)))
    sv = v[0::2, 0::2] + v[1::2, 0::2] + v[0::2, 1::2] + v[1::2, 1::2]
    sw = ww[0::2, 0::2] + ww[1::2, 0::2] + ww[0::2, 1::2] + ww[1::2, 1::2]
    coarse = pull_push(np.where(sw > 0, sv / np.maximum(sw, 1e-9), 0.0), np.minimum(sw, 1.0))
    up = ndi.zoom(coarse, 2, order=1, mode="nearest", grid_mode=True)[:h, :wd]
    return w * val + (1 - w) * up


def smooth_fill(val, known, iters=600):
    """Fill unknown cells so the surface meets the known ones without steps: pull-push gives
    the large-scale shape, then Jacobi iterations of Laplace's equation (known cells fixed)
    remove the jumps pull-push leaves at the edge of the known area."""
    v = pull_push(val, known)
    fixed = known > 0
    if fixed.all():
        return v
    for _ in range(iters):
        p = np.pad(v, 1, mode="edge")
        avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25
        v = np.where(fixed, val, avg)
    return v


def _masked_gauss(v, m, sigma):
    num = ndi.gaussian_filter(v * m, sigma, mode="nearest")
    den = ndi.gaussian_filter(m, sigma, mode="nearest")
    return num / np.maximum(den, 1e-6)


def build_field(region, dem, log=None):
    """Coarse global grid of the synthesised surface: interpolated base elevation and the mean
    slope of the nearby real terrain (measured over short distances)."""
    W, H = region.size_blocks
    step = max(8, int(math.ceil(max(W, H) / 640)))
    nx, nz = W // step + 1, H // step + 1
    X, Z = np.meshgrid(region.X0 + (np.arange(nx) + 0.5) * step, region.Z0 + (np.arange(nz) + 0.5) * step,
                       indexing="ij")
    reach = region.blend + step
    dd = max(4.0, 8.0 / region.scale)  # blocks between the slope samples (>= ~8 m)
    near = np.zeros(X.shape, dtype=bool)
    for v in region.views():
        near |= v.dist(X, Z) <= reach
    val = np.zeros(X.shape)
    slope = np.zeros(X.shape)
    known = np.zeros(X.shape)
    sea_share = np.zeros(X.shape)
    if near.any():
        holes = np.zeros(int(near.sum()))
        w, e, g = region.real_mix(X[near], Z[near], dem, sample_slope=dd, holes=holes)
        val[near], slope[near], known[near] = e, g, (w > 0).astype(np.float64)
        sea_share[near] = holes
    if not known.any():
        raise ValueError("ランドマークの標高を取得できませんでした")
    lo, hi = float(val[known > 0].min()), float(val[known > 0].max())
    base = smooth_fill(val, known)
    # mean slope around each cell (~300 m), spread outwards the same way
    sig = max(1.0, 300.0 / (step * region.scale))
    sl = smooth_fill(_masked_gauss(slope, known, sig), known, iters=200)
    sl = np.clip(ndi.gaussian_filter(sl, 4.0, mode="nearest"), 0.005, 1.0)
    # how much of the land around is sea (1) or land (0), spread outwards
    sea_known = ((sea_share > 0.5) & (known > 0)).astype(np.float64)
    sea = np.clip(smooth_fill(sea_known, known, iters=300), 0.0, 1.0)
    if log:
        log(f"landmark map: {len(region.views())} areas, connecting grid {nx}x{nz} (step {step}), "
            f"elevation {lo:.0f}..{hi:.0f} m, mean slope {float(np.mean(slope[known > 0])):.2f}")
    return {"x0": region.X0, "z0": region.Z0, "step": step, "base": base.astype(np.float32),
            "slope": sl.astype(np.float32), "lo": lo, "hi": hi, "sea": sea.astype(np.float32)}


COVER = ("forest", "farmland", "grass")  # land cover classes spread into the synthesised land


def add_cover(field, region, f):
    """Shares of forest / farmland / grass in each landmark (from its OSM land use), spread
    over the synthesised land the same way as the terrain, so the land between two landmarks
    looks like their surroundings. Land use OSM does not map counts as 'unknown' and is left
    to the terrain rules (forest on slopes, fields on flat ground)."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    step = field["step"]
    nx, nz = field["base"].shape
    X, Z = np.meshgrid(field["x0"] + (np.arange(nx) + 0.5) * step, field["z0"] + (np.arange(nz) + 0.5) * step,
                       indexing="ij")
    vals = np.zeros((len(COVER) + 1, nx, nz))
    known = np.zeros((nx, nz))
    best = np.full((nx, nz), np.inf)
    for v, terr in zip(region.views(), region.territories()):
        area = max(terr.area, 1.0)
        share = []
        for k in COVER:
            polys = [p for p in f.landuse.get(k, []) if p.intersects(terr)]
            share.append(unary_union(polys).intersection(terr).area / area if polys else 0.0)
        urban = [p for k in ("residential", "paved") for p in f.landuse.get(k, []) if p.intersects(terr)]
        share.append(unary_union(urban).intersection(terr).area / area if urban else 0.0)
        d = v.dist(X, Z)
        sel = (d <= region.blend + step) & (d < best)
        for c in range(len(share)):
            vals[c][sel] = share[c]
        known[sel], best[sel] = 1.0, d[sel]
    if known.any():
        field["cover"] = np.stack([np.clip(smooth_fill(vals[c], known, iters=200), 0, 1)
                                   for c in range(len(COVER))]).astype(np.float32)
        field["urban"] = np.clip(smooth_fill(vals[-1], known, iters=200), 0, 1).astype(np.float32)


def cover_at(field, x, z, scale):
    """Land cover code index into COVER (or -1 = leave to the terrain rules) for synthesised land:
    patches of a few hundred metres, in the shares of the nearby landmarks."""
    fx = (np.asarray(x) - field["x0"]) / field["step"] - 0.5
    fz = (np.asarray(z) - field["z0"]) / field["step"] - 0.5
    sh = [ndi.map_coordinates(field["cover"][c], [fx, fz], order=1, mode="nearest") for c in range(len(COVER))]
    urban = ndi.map_coordinates(field["urban"], [fx, fz], order=1, mode="nearest")
    sh[2] = sh[2] + urban  # towns are not copied into the gaps: their share becomes meadows / parks
    tot = sum(sh)
    u = np.clip(0.5 + fbm(x, z, scale, seed=33) * 1.6, 0.0, 0.9999)  # roughly uniform 0..1, in patches
    out = np.full(np.shape(x), -1, dtype=np.int64)
    acc = np.zeros(np.shape(x))
    for c in range(len(COVER)):
        lo = acc.copy()
        acc = acc + sh[c]
        out = np.where((u >= lo) & (u < acc), c, out)
    return np.where(tot > 0.05, out, -1)


# ---------------------------------------------------------------- features
def clip_features(f, area):
    """Features cut to a block rectangle (x0, z0, x1, z1) or a polygon. Buildings are kept whole
    if their centre is inside; points are filtered."""
    from dataclasses import replace

    from shapely.geometry import Point, box

    from .osm import Features
    r = box(*area) if isinstance(area, tuple) else area
    out = Features()

    def lines(g):
        if g.is_empty:
            return []
        if g.geom_type == "LineString":
            return [g] if g.length > 0.5 else []
        if hasattr(g, "geoms"):
            return [p for q in g.geoms for p in lines(q)]
        return []

    def polys(g):
        if g.is_empty:
            return []
        if g.geom_type == "Polygon":
            return [g]
        if hasattr(g, "geoms"):
            return [p for q in g.geoms for p in polys(q)]
        return []

    for road in f.roads:
        for part in lines(road.line.intersection(r)):
            out.roads.append(replace(road, line=part, deck=None))
    for line, width, depth in f.waterways:
        for part in lines(line.intersection(r)):
            out.waterways.append((part, width, depth))
    rivers = getattr(f, "water_river", None) or [False] * len(f.water)
    for p, river in zip(f.water, rivers):
        got = polys(p.intersection(r))
        out.water.extend(got)
        out.water_river.extend([river] * len(got))
    for p in f.sea:
        out.sea.extend(polys(p.intersection(r)))
    for k, ps in f.landuse.items():
        for p in ps:
            got = polys(p.intersection(r))
            if got:
                out.landuse.setdefault(k, []).extend(got)
    out.buildings = [b for b in f.buildings if r.contains(b.poly.representative_point())]
    for name in ("towers", "poles", "lights", "benches"):
        setattr(out, name, [pt for pt in getattr(f, name) if r.contains(Point(pt))])
    out.structures = [st for st in getattr(f, "structures", []) if r.contains(Point(st.x, st.z))]
    return out


def _bezier(p0, t0, p1, t1, k=1 / 3):
    """Cubic curve from p0 leaving along t0 to p1 arriving against t1 (t1 points out of p1)."""
    L = float(np.hypot(*(p1 - p0)))
    c1, c2 = p0 + t0 * L * k, p1 + t1 * L * k
    t = np.linspace(0, 1, max(4, int(L / 2)))[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t * t * c2 + t ** 3 * p1


def _ends(lines, seam, tol=1.0):
    """Line ends lying on the seam: (index, at_start, point, outward unit direction)."""
    from shapely.geometry import Point
    out = []
    for k, line in enumerate(lines):
        c = np.asarray(line.coords)
        if len(c) < 2:
            continue
        for start in (True, False):
            pt = c[0] if start else c[-1]
            if seam.distance(Point(pt)) > tol:
                continue
            nxt = c[1] if start else c[-2]
            d = pt - nxt
            n = float(np.hypot(*d))
            if n > 1e-9:
                out.append((k, start, pt, d / n))
    return out


def _trim(line, start, r):
    """The line without its first (start=True) or last r blocks; returns (line, new end, outward dir)."""
    from shapely.ops import substring
    L = line.length
    r = min(r, 0.45 * L)
    cut = substring(line, r, L) if start else substring(line, 0, L - r)
    c = np.asarray(cut.coords)
    if len(c) < 2:
        return line, None, None
    pt, nxt = (c[0], c[1]) if start else (c[-1], c[-2])
    d = pt - nxt
    return cut, pt, d / (float(np.hypot(*d)) or 1.0)


def stitch(fvs, region, params):
    """Join roads and rivers of overlapping landmarks across the seams of their overlaps.
    Ends facing each other are paired (nearest first, similar road class) and joined with a
    smooth curve; an end without a partner joins the nearest road / river of the other side.
    `fvs`: per-view features, already cut to their territories. Returns (roads, rivers) joined."""
    from dataclasses import replace

    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union

    from .osm import Road
    n_roads = n_rivers = 0
    for i, j, seam in region.seams():
        maxd = max(40.0, 0.25 * seam.length)
        A, B = fvs[i], fvs[j]
        # ---- roads (tunnels / bridge decks are left alone)
        ra = [k for k, r in enumerate(A.roads) if not r.tunnel]
        rb = [k for k, r in enumerate(B.roads) if not r.tunnel]
        ea = [(ra[k], *e[1:]) for e in _ends([A.roads[q].line for q in ra], seam) for k in [e[0]]]
        eb = [(rb[k], *e[1:]) for e in _ends([B.roads[q].line for q in rb], seam) for k in [e[0]]]
        n_roads += _join(A.roads, B.roads, ea, eb, maxd, rank=lambda r: r.priority,
                         compat=lambda a, b: abs(a.priority - b.priority) <= 3,
                         make=lambda src, other, line: replace(src, line=line, width=max(src.width, other.width),
                                                              priority=max(src.priority, other.priority),
                                                              bridge=False, deck=None, kind="seam"),
                         get=lambda r: r.line, put=lambda r, line: replace(r, line=line, deck=None),
                         t_make=lambda src, line: replace(src, line=line, bridge=False, deck=None, kind="seam"))
        # ---- rivers and streams
        wa, wb = _ends([w[0] for w in A.waterways], seam), _ends([w[0] for w in B.waterways], seam)
        n_rivers += _join(A.waterways, B.waterways, wa, wb, maxd, rank=lambda w: 3 + w[1], compat=lambda a, b: True,
                          make=lambda src, other, line: (line, max(src[1], other[1]), max(src[2], other[2])),
                          get=lambda w: w[0], put=lambda w, line: (line, w[1], w[2]),
                          t_make=lambda src, line: (line, src[1], src[2]))
    return n_roads, n_rivers


def _join(LA, LB, ea, eb, maxd, rank, compat, make, get, put, t_make):
    """Pair ends of LA and LB across a seam and join them; unpaired ends T-join the other side
    (bigger roads first; later ones may also join the links made before, so several ends near
    each other branch off one link instead of running side by side). Small paths (rank < 3)
    only join within maxd."""
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points, unary_union
    pairs = []
    for a in ea:
        for b in eb:
            d = float(np.hypot(*(a[2] - b[2])))
            if d <= maxd and compat(LA[a[0]], LB[b[0]]):
                pairs.append((d, a, b))
    pairs.sort(key=lambda t: t[0])
    used_a, used_b, added = set(), set(), []
    for d, a, b in pairs:
        ka, kb = (a[0], a[1]), (b[0], b[1])
        if ka in used_a or kb in used_b:
            continue
        used_a.add(ka)
        used_b.add(kb)
        r = max(6.0, 0.75 * d)
        la, pa, ta = _trim(get(LA[a[0]]), a[1], r)
        lb, pb, tb = _trim(get(LB[b[0]]), b[1], r)
        if pa is None or pb is None:
            continue
        LA[a[0]], LB[b[0]] = put(LA[a[0]], la), put(LB[b[0]], lb)
        added.append(("A", make(LA[a[0]], LB[b[0]], LineString(_bezier(pa, ta, pb, tb)))))
    # unpaired ends: join the nearest line of the other side (a tributary / T junction)
    for ends, own, other, used, side in ((ea, LA, LB, used_a, "A"), (eb, LB, LA, used_b, "B")):
        if not other:
            continue
        targets = [get(x) for x in other] + [get(x) for _, x in added]
        for e in sorted(ends, key=lambda e: -rank(own[e[0]])):
            if (e[0], e[1]) in used:
                continue
            target = unary_union(targets)
            q = np.asarray(nearest_points(target, Point(e[2]))[0].coords[0])
            d = float(np.hypot(*(q - e[2])))
            reach = max(3 * maxd, 300.0) if rank(own[e[0]]) >= 3 else maxd  # a dead end on the seam looks cut off
            if d > reach or d < 1.0:
                continue
            line, pe, te = _trim(get(own[e[0]]), e[1], max(4.0, 0.5 * d))
            if pe is None:
                continue
            own[e[0]] = put(own[e[0]], line)
            to = (pe - q) / (float(np.hypot(*(pe - q))) or 1.0)
            added.append((side, t_make(own[e[0]], LineString(_bezier(pe, te, q, to)))))
            targets.append(get(added[-1][1]))
    for side, item in added:
        (LA if side == "A" else LB).append(item)
    return len(added)


def merge_features(dst, src):
    for name in ("roads", "waterways", "water", "water_river", "sea", "buildings", "towers", "poles", "lights", "benches",
                 "structures"):
        getattr(dst, name).extend(getattr(src, name))
    for k, ps in src.landuse.items():
        dst.landuse.setdefault(k, []).extend(ps)


def _anchor(f, v, target, gap):
    """Where a connecting road leaves view v towards `target` (x, z): the end of a real road on
    the rectangle's edge (bigger roads preferred), else the nearest point of the edge."""
    x0, z0, x1, z1 = v.rect()
    best = None
    for road in f.roads:
        if road.priority < 4 or road.bridge or road.tunnel:
            continue
        for px, pz in (road.line.coords[0], road.line.coords[-1]):
            on_edge = min(abs(px - x0), abs(px - x1), abs(pz - z0), abs(pz - z1)) < 1.5
            if not on_edge or not (x0 - 1.5 <= px <= x1 + 1.5 and z0 - 1.5 <= pz <= z1 + 1.5):
                continue
            score = math.hypot(target[0] - px, target[1] - pz) + (9 - road.priority) * 0.15 * gap
            if best is None or score < best[0]:
                best = (score, (px, pz), road.width, road.surface)
    if best is None:
        px = min(max(target[0], x0), x1)
        pz = min(max(target[1], z0), z1)
        if x0 < px < x1 and z0 < pz < z1:  # target inside (should not happen): use the centre line
            px = x1 if target[0] > (x0 + x1) / 2 else x0
        point, width, surface = (px, pz), None, "asphalt"
    else:
        point, width, surface = best[1:]
    # outward normal of the edge the point lies on
    px, pz = point
    d = {(-1, 0): abs(px - x0), (1, 0): abs(px - x1), (0, -1): abs(pz - z0), (0, 1): abs(pz - z1)}
    normal = min(d, key=d.get)
    return np.array(point, dtype=np.float64), np.array(normal, dtype=np.float64), width, surface


def connect_roads(f, region, params, ground_y_at):
    """Roads between neighbouring landmarks (Bezier curves leaving each edge at a right angle).
    Parts over the synthesised sea become bridges."""
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union

    from .osm import Road, _along, stable_hash
    views = region.views()
    if not region.links:
        return 0
    overlapping = {(i, j) for i, j, _ in region.overlaps()}  # joined across their seams instead
    rects = unary_union([box(*v.rect()).buffer(-1.0) for v in views])
    width_def = max(2, int(round(params["roads"]["tertiary"][0] / region.scale)))
    sea_y = float(region.vertical.y(0.0)) - 0.5
    added = 0
    for i, j in region.links:
        if (min(i, j), max(i, j)) in overlapping:
            continue
        a, b = views[i], views[j]
        ca = ((a.X0 + a.X1) / 2, (a.Z0 + a.Z1) / 2)
        cb = ((b.X0 + b.X1) / 2, (b.Z0 + b.Z1) / 2)
        pa, na, wa, sa = _anchor(f, a, cb, region.gap)
        pb, nb, wb, sb = _anchor(f, b, ca, region.gap)
        L = float(np.hypot(*(pb - pa)))
        if L < 2:
            continue
        c1, c2 = pa + na * 0.35 * L, pb + nb * 0.35 * L
        t = np.linspace(0, 1, max(8, int(L / 3)))[:, None]
        pts = (1 - t) ** 3 * pa + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t * t * c2 + t ** 3 * pb
        width = max(width_def, wa or 0, wb or 0)
        surface = "asphalt" if "asphalt" in (sa, sb) else sa
        rid = stable_hash("link", i, j) & 0x7FFFFFFF
        for part in getattr(LineString(pts).difference(rects), "geoms", None) or [LineString(pts).difference(rects)]:
            if part.is_empty or part.geom_type != "LineString" or part.length < 2:
                continue
            c = np.array(part.coords)
            wet = ground_y_at(c[:, 0], c[:, 1]) < sea_y
            wet &= ~region.inside(c[:, 0], c[:, 1])
            # split into dry roads and bridges over the sea
            k = 0
            while k < len(c) - 1:
                m = k
                while m < len(c) - 1 and wet[m + 1] == wet[k]:
                    m += 1
                seg = c[k:m + 2]  # runs share their end points, so the road stays continuous
                if len(seg) >= 2:
                    f.roads.append(Road(LineString(seg), width, surface, 5, bool(wet[k]), False, rid, "connector"))
                    added += 1
                k = m + 1
    o = params["objects"]["poles"]
    if o["on"]:
        spacing = o["spacing_m"] / region.scale
        for r in f.roads[-added:] if added else []:
            if not r.bridge:
                _along(r, spacing, lambda r: r.width / 2 + 1.5, 1, f.poles)
    return added


def extend_dead_ends(f, region, params):
    """Roads cut off at a landmark's edge (towards the synthesised land) continue outwards:
    bigger ones join the nearest connecting road (or a join made before), the rest fade out
    as a short dirt track into the woods, like a forest road."""
    from shapely.geometry import LineString, MultiLineString, Point, box
    from shapely.ops import nearest_points, unary_union

    from .osm import Road, stable_hash
    views = region.views()
    rects = unary_union([box(*v.rect()).buffer(-1.0) for v in views])
    seams = unary_union([s for _, _, s in region.seams()]) if region.overlaps() else None
    links = [r.line for r in f.roads if r.kind == "connector"]
    link_ends = [Point(c) for ln in links for c in (ln.coords[0], ln.coords[-1])]
    ends = []
    for k, r in enumerate(f.roads):
        if r.tunnel or r.bridge or r.kind in ("connector", "seam", "track_ext"):
            continue
        c = np.asarray(r.line.coords)
        if len(c) < 2:
            continue
        for start in (True, False):
            pt, nxt = (c[0], c[1]) if start else (c[-1], c[-2])
            P = Point(pt)
            on_edge = any(min(abs(pt[0] - v.X0), abs(pt[0] - v.X1), abs(pt[1] - v.Z0), abs(pt[1] - v.Z1)) < 1.5
                          and v.X0 - 1.5 <= pt[0] <= v.X1 + 1.5 and v.Z0 - 1.5 <= pt[1] <= v.Z1 + 1.5 for v in views)
            if not on_edge or rects.contains(P) or (seams is not None and seams.distance(P) < 2.0):
                continue
            if any(P.distance(q) < 2.0 for q in link_ends):  # already the start of a connecting road
                continue
            d = pt - nxt
            n = float(np.hypot(*d))
            if n > 1e-9:
                v = min(views, key=lambda v: v.dist(pt[0], pt[1]) - v.depth(pt[0], pt[1]))
                gaps = {(-1.0, 0.0): abs(pt[0] - v.X0), (1.0, 0.0): abs(pt[0] - v.X1),
                        (0.0, -1.0): abs(pt[1] - v.Z0), (0.0, 1.0): abs(pt[1] - v.Z1)}
                normal = np.array(min(gaps, key=gaps.get))  # outward normal of the edge it ends on
                d = d / n
                if float(np.dot(d, normal)) < 0.5:  # running along the edge: turn it outwards
                    d = d + normal * 1.5
                    d /= float(np.hypot(*d))
                ends.append((r.priority, k, pt, d, normal))
    reach = max(2.0 * region.gap, 200.0)
    track_len = max(12.0, min(region.gap * 0.45, 120.0 / region.scale))
    track_w = max(1, int(round(3 / region.scale)))
    targets = list(links)
    joined = tracks = 0
    for prio, k, pt, d, normal in sorted(ends, key=lambda e: -e[0]):
        r = f.roads[k]
        line = None
        if prio >= 4 and targets:
            q = np.asarray(nearest_points(unary_union(targets), Point(pt))[0].coords[0])
            dist = float(np.hypot(*(q - pt)))
            u = (q - pt) / dist if dist > 0 else d
            ahead = float(np.dot(d, u)) > 0.5 and float(np.dot(normal, u)) > 0.3  # in front, away from the edge
            if 2.0 < dist <= reach and ahead:  # (otherwise it would run along the landmark's edge)
                to = (pt - q) / dist
                line, kind, width, surface, p_new = LineString(_bezier(pt, d, q, to)), "track_ext", r.width, r.surface, prio
                joined += 1
        if line is None:
            if prio < 2:
                continue
            h = stable_hash("dead", r.osm_id, round(float(pt[0])), round(float(pt[1])))
            bend = ((h & 0xFF) / 255.0 - 0.5) * 0.9  # gentle random curve
            side = np.array([-d[1], d[0]])
            end = pt + d * track_len + side * bend * track_len * 0.5
            line, kind, width, surface, p_new = (LineString(_bezier(pt, d, end, -(d + side * bend) / np.hypot(*(d + side * bend)))),
                                                 "track_ext", track_w, "dirt", 2)
            tracks += 1
        part = line.difference(rects)
        parts = [part] if part.geom_type == "LineString" else list(getattr(part, "geoms", []))
        for g in parts:
            if g.geom_type == "LineString" and g.length >= 2:
                f.roads.append(Road(g, width, surface, p_new, False, False, r.osm_id, kind))
                if p_new >= 4:
                    targets.append(g)
    return joined, tracks
