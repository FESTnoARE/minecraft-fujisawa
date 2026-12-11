"""Region: area, projection, landmark compression and the elevation -> y mapping.

Block coordinates: X east, Z south, origin at the region origin (default: bbox centre).
  metres (projection) -> warp (landmark compression, per axis) -> / scale -> blocks

Two kinds of region share the interface below (to_block, to_latlon, local_scale, tiles ...):
  Region          "area" map: one area, optionally with landmarks kept at true scale, optionally cut
                  to a polygon / freehand shape (outside it: the flat world, or sea)
  LandmarkRegion  "landmarks" map (landmap.py): only the landmarks, joined by synthesised terrain
"""

import math
from dataclasses import dataclass, field

import numpy as np

MIN_Y, MAX_Y = -64, 320  # Bedrock overworld (MAX_Y exclusive)
TILE = 256


def _m_per_deg(lat):
    """WGS84 metres per degree of latitude / longitude at `lat`."""
    a, e2 = 6378137.0, 6.69437999014e-3
    s = math.sin(math.radians(lat))
    w = math.sqrt(1 - e2 * s * s)
    return math.radians(1) * a * (1 - e2) / w**3, math.radians(1) * a * math.cos(math.radians(lat)) / w


# ---------------------------------------------------------------- vertical
@dataclass
class VerticalMap:
    """Elevation (m) -> y. True scale `m_per_block` up to knee_lo, compressed to
    `upper_m_per_block` above knee_hi, with a linear blend of the slope between."""

    base_elev: float = 0.0
    base_y: int = -58
    m_per_block: float = 1.0
    knee_lo: float = 1e9
    knee_hi: float = 1e9
    upper_m_per_block: float = 1.0
    top_y: int = 285  # highest ground y the auto mode aims for (room for trees / buildings)

    def y(self, e):
        e = np.asarray(e, dtype=np.float64)
        s1 = 1.0 / self.m_per_block
        s2 = 1.0 / self.upper_m_per_block
        w = max(self.knee_hi - self.knee_lo, 1e-9)
        lo = (e - self.base_elev) * s1
        t = np.clip(e - self.knee_lo, 0, w)
        mid = (self.knee_lo - self.base_elev) * s1 + s1 * t + (s2 - s1) * t * t / (2 * w)
        hi = mid + np.clip(e - self.knee_hi, 0, None) * s2
        return self.base_y + np.where(e <= self.knee_lo, lo, hi)

    @classmethod
    def auto(cls, e_min, e_max, m_per_block=1.0, base_y=-58, top_y=285, knee_frac=0.35, knee_width_blocks=40):
        """Linear if the range fits, otherwise keep the lower part at true scale and
        compress the upper part so that e_max lands on top_y."""
        avail = top_y - base_y
        v = cls(base_elev=e_min, base_y=base_y, m_per_block=m_per_block, top_y=top_y)
        if (e_max - e_min) / m_per_block <= avail:
            return v
        v.knee_lo = e_min + knee_frac * avail * m_per_block
        v.knee_hi = v.knee_lo + knee_width_blocks * m_per_block
        lower = (v.knee_lo - e_min) / m_per_block
        w = v.knee_hi - v.knee_lo
        # avail = lower + w*s1 + (s2-s1)*w/2 + (e_max-knee_hi)*s2  ->  solve for s2
        s1 = 1.0 / m_per_block
        rest = avail - lower - w * s1 / 2
        s2 = rest / (w / 2 + max(e_max - v.knee_hi, 1e-9))
        if s2 <= 0 or s2 >= s1:  # degenerate: fall back to uniform compression
            return cls(base_elev=e_min, base_y=base_y, m_per_block=(e_max - e_min) / avail, top_y=top_y)
        v.upper_m_per_block = 1.0 / s2
        return v

    def to_dict(self):
        return dict(self.__dict__)


# ---------------------------------------------------------------- landmarks
@dataclass
class Landmark:
    name: str
    bbox: tuple  # south, west, north, east


class AxisWarp:
    """Monotonic per-axis map metres -> warped metres (identity when no bands)."""

    def __init__(self, lo, hi, bands, compress, blend):
        self.identity = not bands or compress <= 1.0
        if self.identity:
            return
        step = 1.0
        n = int(math.ceil((hi - lo) / step)) + 1
        m = lo + np.arange(n) * step
        inside = np.zeros(n)
        for a, b in bands:
            inside[(m >= min(a, b)) & (m <= max(a, b))] = 1.0
        if blend > 0:  # smooth the edges of the true-scale bands
            k = max(1, int(blend / step))
            ker = np.ones(2 * k + 1) / (2 * k + 1)
            inside = np.convolve(np.pad(inside, k, mode="edge"), ker, mode="valid")
        density = 1.0 / compress + (1.0 - 1.0 / compress) * inside
        w = np.concatenate([[0.0], np.cumsum((density[1:] + density[:-1]) / 2 * step)])
        w -= np.interp(0.0, m, w)  # keep the origin fixed
        self.m, self.w = m, w
        self.density = density

    def fwd(self, v):
        if self.identity:
            return np.asarray(v, dtype=np.float64)
        return np.interp(v, self.m, self.w, left=None, right=None) + _extrap(v, self.m, self.w)

    def inv(self, v):
        if self.identity:
            return np.asarray(v, dtype=np.float64)
        return np.interp(v, self.w, self.m) + _extrap(v, self.w, self.m)

    def local(self, v):
        """d(warped)/d(metres) at v (1 = true scale)."""
        if self.identity:
            return np.ones_like(np.asarray(v, dtype=np.float64))
        return np.interp(v, self.m, self.density)


def _extrap(v, xs, ys):
    """Linear extrapolation beyond the table ends (np.interp clamps)."""
    v = np.asarray(v, dtype=np.float64)
    lo_slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
    hi_slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return np.where(v < xs[0], (v - xs[0]) * lo_slope, 0.0) + np.where(v > xs[-1], (v - xs[-1]) * hi_slope, 0.0)


# ---------------------------------------------------------------- region
class _Tiled:
    """Tile helpers shared by both region kinds (needs X0, Z0, X1, Z1 and vertical)."""

    def elev_to_y(self, e):
        return self.vertical.y(e)

    def tiles(self, area=None):
        x0, z0, x1, z1 = area or (self.X0, self.Z0, self.X1, self.Z1)
        x0, z0 = (x0 // TILE) * TILE, (z0 // TILE) * TILE
        x1, z1 = -(-x1 // TILE) * TILE, -(-z1 // TILE) * TILE
        return [(x, z) for z in range(z0, z1, TILE) for x in range(x0, x1, TILE)]

    def tile_count(self, area=None):
        x0, z0, x1, z1 = area or (self.X0, self.Z0, self.X1, self.Z1)
        x0, z0 = (x0 // TILE) * TILE, (z0 // TILE) * TILE
        x1, z1 = -(-x1 // TILE) * TILE, -(-z1 // TILE) * TILE
        return max(0, (x1 - x0) // TILE) * max(0, (z1 - z0) // TILE)

    @property
    def size_blocks(self):
        return self.X1 - self.X0, self.Z1 - self.Z0


SHAPE_MAX_POINTS = 5000
OUTSIDE = ("flat", "sea")


def shape_spec(pts):
    """A drawn outline [[lat, lon], ...] (polygon or freehand) -> tuple of (lat, lon); None for none."""
    if not pts:
        return None
    try:
        out = tuple((float(a), float(b)) for a, b in pts)
    except (TypeError, ValueError):
        raise ValueError("形の頂点は [緯度, 経度] の並びにしてください")
    if len(out) > 1 and out[0] == out[-1]:
        out = out[:-1]
    if len(out) < 3:
        raise ValueError("形には 3 つ以上の頂点が必要です")
    if len(out) > SHAPE_MAX_POINTS:
        raise ValueError(f"形の頂点が多すぎます(上限 {SHAPE_MAX_POINTS})")
    if not all(-85 <= a <= 85 and -180 <= b <= 180 for a, b in out):
        raise ValueError("形の頂点が地図の外にあります")
    return out


def shape_bbox(shape):
    lat = [p[0] for p in shape]
    lon = [p[1] for p in shape]
    return (min(lat), min(lon), max(lat), max(lon))


def check_bbox(bbox, max_side_km):
    s, w, n, e = bbox
    if not (-85 < s < n < 85 and -180 <= w < e <= 180):
        raise ValueError("範囲の緯度経度が不正です")
    side = max((n - s) * 111.0, (e - w) * 111.0 * math.cos(math.radians((s + n) / 2)))
    if side > max_side_km:
        raise ValueError(f"範囲が広すぎます(一辺 {side:.0f} km。上限 {max_side_km} km)")


@dataclass
class Region(_Tiled):
    bbox: tuple  # south, west, north, east (degrees)
    scale: float = 1.0  # metres per block (horizontal, true-scale parts)
    projection: str = "tmerc"  # "tmerc" or "equirect"
    origin: tuple = None  # (lat, lon); default bbox centre
    landmarks: list = field(default_factory=list)
    compress: float = 4.0  # outside landmarks: k times fewer blocks per metre
    blend_m: float = 100.0
    vertical: VerticalMap = field(default_factory=VerticalMap)
    warp: str = "axis"  # landmark compression: "axis" (per axis, older worlds) | "2d" (warp2d.py)
    shape: tuple = None  # area mode: outline ((lat, lon), ...) drawn on the map; the bbox is its bounds
    outside: str = "flat"  # outside the shape: "flat" (like the flat world beyond the map) or "sea"

    MAX_SIDE_KM = 500
    mode = "area"

    def __post_init__(self):
        check_bbox(self.bbox, self.MAX_SIDE_KM)
        s, w, n, e = self.bbox
        if not (0.1 - 1e-9 <= self.scale <= 1000):
            raise ValueError("縮尺は 0.1〜1000 m/ブロックにしてください")
        if self.origin is None:
            self.origin = ((s + n) / 2, (w + e) / 2)
        self.lat0, self.lon0 = self.origin
        self.m_lat, self.m_lon = _m_per_deg(self.lat0)
        if self.projection == "tmerc":
            from pyproj import Transformer
            crs = (f"+proj=tmerc +lat_0={self.lat0} +lon_0={self.lon0} +k=1 +x_0=0 +y_0=0 "
                   "+ellps=WGS84 +units=m +no_defs")
            self._fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            self._inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        corners_lat = np.array([s, s, n, n, s, n, (s + n) / 2, (s + n) / 2])
        corners_lon = np.array([w, e, w, e, (w + e) / 2, (w + e) / 2, w, e])
        mx, mz = self._project(corners_lat, corners_lon)
        bands_x, bands_z = [], []
        for lm in self.landmarks:
            ls, lw, ln, le = lm.bbox
            lx, lz = self._project(np.array([ls, ln, ls, ln]), np.array([lw, lw, le, le]))
            bands_x.append((float(lx.min()), float(lx.max())))
            bands_z.append((float(lz.min()), float(lz.max())))
        pad = 4 * self.blend_m + 1000
        if self.warp not in ("axis", "2d"):
            raise ValueError("圧縮のしかたは axis か 2d です")
        self.w2 = None
        if self.warp == "2d" and self.landmarks and self.compress > 1.0:
            from .warp2d import cached
            rects = tuple((round(a[0], 3), round(b[0], 3), round(a[1], 3), round(b[1], 3))
                          for a, b in zip(bands_x, bands_z))
            self.w2 = cached(round(float(mx.min() - pad), 3), round(float(mx.max() + pad), 3),
                             round(float(mz.min() - pad), 3), round(float(mz.max() + pad), 3),
                             rects, float(self.compress), float(self.blend_m))
            # the warped image of the bbox is not a rectangle: bound it by its whole outline
            t = np.linspace(0, 1, 200)
            olat = np.concatenate([s + 0 * t, n + 0 * t, s + (n - s) * t, s + (n - s) * t])
            olon = np.concatenate([w + (e - w) * t, w + (e - w) * t, w + 0 * t, e + 0 * t])
            mx, mz = self._project(olat, olon)
            wx_, wz_ = self.w2.fwd(mx, mz)
            bx, bz = wx_ / self.scale, wz_ / self.scale
        else:
            self.wx = AxisWarp(mx.min() - pad, mx.max() + pad, bands_x, self.compress, self.blend_m)
            self.wz = AxisWarp(mz.min() - pad, mz.max() + pad, bands_z, self.compress, self.blend_m)
            bx, bz = self.wx.fwd(mx) / self.scale, self.wz.fwd(mz) / self.scale
        self.X0 = int(math.floor(bx.min() / TILE) * TILE)
        self.X1 = int(math.ceil(bx.max() / TILE) * TILE)
        self.Z0 = int(math.floor(bz.min() / TILE) * TILE)
        self.Z1 = int(math.ceil(bz.max() / TILE) * TILE)
        if self.outside not in OUTSIDE:
            raise ValueError("形の外側は flat か sea です")
        self.shape_xz = self._shape_blocks() if self.shape else None
        self._tiles_cache = {}

    def _shape_blocks(self):
        """The shape in block coords (edges densified so the landmark warp bends them as it should)."""
        import shapely
        from shapely.geometry import Polygon
        pts = np.array(self.shape + (self.shape[0],), dtype=np.float64)
        dm = np.hypot(np.diff(pts[:, 0]) * self.m_lat, np.diff(pts[:, 1]) * self.m_lon)
        step = max(4.0 * self.scale, dm.sum() / 20000)
        lat, lon = [], []
        for k in range(len(pts) - 1):
            t = np.arange(max(1, int(math.ceil(dm[k] / step)))) / max(1, int(math.ceil(dm[k] / step)))
            lat.append(pts[k, 0] + (pts[k + 1, 0] - pts[k, 0]) * t)
            lon.append(pts[k, 1] + (pts[k + 1, 1] - pts[k, 1]) * t)
        x, z = self.to_block(np.concatenate(lat), np.concatenate(lon))
        g = shapely.make_valid(Polygon(np.column_stack([x, z])))  # freehand outlines may cross themselves
        g = shapely.union_all([p for p in getattr(g, "geoms", [g]) if p.geom_type in ("Polygon", "MultiPolygon")]) \
            if g.geom_type == "GeometryCollection" else g
        if g.is_empty or g.area < 1.0:
            raise ValueError("形が小さすぎるか、正しくありません")
        shapely.prepare(g)
        return g

    def in_shape(self, x, z):
        """True where block coords (x, z) are inside the drawn shape (everywhere when there is none)."""
        if self.shape_xz is None:
            return np.ones(np.broadcast_shapes(np.shape(x), np.shape(z)), bool)
        import shapely
        x, z = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64))
        return shapely.contains_xy(self.shape_xz, x, z)

    def tiles(self, area=None):
        """Tiles of the area (or of the bbox `area`); with a shape, only the tiles it touches."""
        t = super().tiles(area)
        if self.shape_xz is None or len(t) > 1_000_000:  # (that big is over every limit anyway)
            return t
        key = tuple(area) if area else None
        if key not in self._tiles_cache:
            import shapely
            a = np.array(t, dtype=np.float64).reshape(-1, 2)
            hit = shapely.intersects(self.shape_xz, shapely.box(a[:, 0], a[:, 1], a[:, 0] + TILE, a[:, 1] + TILE))
            self._tiles_cache[key] = [p for p, h in zip(t, hit) if h]
        return list(self._tiles_cache[key])

    def tile_count(self, area=None):
        return len(self.tiles(area)) if self.shape_xz is not None else super().tile_count(area)

    # metres in the projection plane (x east, z south)
    def _project(self, lat, lon):
        lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        if self.projection == "tmerc":
            e, n = self._fwd.transform(lon, lat)
            return np.asarray(e), -np.asarray(n)
        return (lon - self.lon0) * self.m_lon, (self.lat0 - lat) * self.m_lat

    def _unproject(self, mx, mz):
        mx, mz = np.asarray(mx, dtype=np.float64), np.asarray(mz, dtype=np.float64)
        if self.projection == "tmerc":
            lon, lat = self._inv.transform(mx, -mz)
            return np.asarray(lat), np.asarray(lon)
        return self.lat0 - mz / self.m_lat, self.lon0 + mx / self.m_lon

    def to_block(self, lat, lon):
        mx, mz = self._project(lat, lon)
        if self.w2 is not None:
            wx, wz = self.w2.fwd(mx, mz)
            return wx / self.scale, wz / self.scale
        return self.wx.fwd(mx) / self.scale, self.wz.fwd(mz) / self.scale

    def to_latlon(self, x, z):
        if self.w2 is not None:
            x, z = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64))
            mx, mz = self.w2.inv(x * self.scale, z * self.scale)
            return self._unproject(mx, mz)
        mx = self.wx.inv(np.asarray(x, dtype=np.float64) * self.scale)
        mz = self.wz.inv(np.asarray(z, dtype=np.float64) * self.scale)
        return self._unproject(mx, mz)

    def metric(self, x, z):
        """(c, a) at block coords: c = linear compression (1 = true scale, sqrt of the area
        factor), a = anisotropy (1 = cells keep their shape, 1/compress = squashed one way)."""
        if self.w2 is not None:
            x, z = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64))
            return self.w2.metric(x * self.scale, z * self.scale)
        dx, dz = self.axis_density(x, z)
        return np.sqrt(dx * dz), np.minimum(dx, dz) / np.maximum(dx, dz)

    def local_scale(self, x, z):
        """Metres per block at block coords (>= scale; larger in compressed parts)."""
        if self.w2 is not None:
            return self.scale / self.metric(x, z)[0]
        mx = self.wx.inv(np.asarray(x, dtype=np.float64) * self.scale)
        mz = self.wz.inv(np.asarray(z, dtype=np.float64) * self.scale)
        f = np.sqrt(self.wx.local(mx) * self.wz.local(mz))
        return self.scale / f

    def compression_factor(self, x, z):
        """1 in true-scale parts, 1/compress far outside landmarks."""
        return self.scale / self.local_scale(x, z)

    def axis_density(self, x, z):
        """Per-axis d(warped)/d(metres) at block coords: (x, z), 1 = true scale."""
        mx = self.wx.inv(np.asarray(x, dtype=np.float64) * self.scale)
        mz = self.wz.inv(np.asarray(z, dtype=np.float64) * self.scale)
        return self.wx.local(mx), self.wz.local(mz)

    def fetch_boxes(self):
        """lat/lon boxes whose OSM / building data the map needs."""
        return [tuple(self.bbox)]

    def default_spawn(self):
        if self.shape_xz is not None:  # the bbox centre can be outside (a crescent ...)
            c = self.shape_xz.centroid
            if not self.shape_xz.contains(c):
                c = self.shape_xz.representative_point()
            return float(c.x), float(c.y)
        return (self.X0 + self.X1) / 2, (self.Z0 + self.Z1) / 2

    def coord_key(self):
        """What fixes the block coordinates: a world can only be extended with the same key."""
        return {"mode": "area", "warp": self.warp,
                "projection": self.projection, "scale": round(self.scale, 9),
                "origin": [round(v, 6) for v in self.origin], "compress": round(self.compress, 9),
                "landmarks": self.to_dict()["landmarks"], "vertical": self.vertical.to_dict()}

    def to_dict(self):
        return {"bbox": list(self.bbox), "scale": self.scale, "projection": self.projection,
                "origin": list(self.origin), "compress": self.compress, "blend_m": self.blend_m,
                "landmarks": [{"name": l.name, "bbox": list(l.bbox)} for l in self.landmarks],
                "vertical": self.vertical.to_dict(), "warp": self.warp,
                **({"shape": [list(p) for p in self.shape], "outside": self.outside} if self.shape else {})}

    @classmethod
    def from_dict(cls, d):
        if d.get("mode", "area") == "landmarks":
            from .landmap import LandmarkRegion
            return LandmarkRegion.from_dict(d)
        if d.get("mode") == "object":
            raise ValueError("オブジェクトモード(Mapillary の写真からの 3 次元復元)はなくなりました。"
                             "エリアマップで範囲を描いて作り直してください")
        shape = shape_spec(d.get("shape"))
        if shape:
            d = {**d, "bbox": shape_bbox(shape)}
        v = d.get("vertical")
        return cls(bbox=tuple(d["bbox"]), scale=float(d.get("scale", 1.0)),
                   projection=d.get("projection", "tmerc"),
                   origin=tuple(d["origin"]) if d.get("origin") else None,
                   landmarks=[Landmark(l.get("name", ""), tuple(l["bbox"])) for l in d.get("landmarks", [])],
                   compress=float(d.get("compress", 4.0)), blend_m=float(d.get("blend_m", 100.0)),
                   vertical=VerticalMap(**v) if isinstance(v, dict) else VerticalMap(),
                   warp=d.get("warp") or "axis",  # older projects / worlds: per-axis
                   shape=shape, outside=d.get("outside") or "flat")
