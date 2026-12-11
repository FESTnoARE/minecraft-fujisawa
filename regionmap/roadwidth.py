"""One width per road route, measured on the finest aerial photos (sources/pavement.py).

A route is a chain of OSM ways of the same kind: ways that share an end node and the same
name / ref, and unnamed ways that simply continue each other (exactly two of that kind meet at
the node). Along every paved way of the route, cross-sections every STATION_M metres are sampled
on the photo; the colour of the middle (half the OSM width, at most 1 m to each side) is the
road's colour, and the road reaches on each side as far as the photo keeps that colour (a gap of
GAP_M ends it, so does a building). A cross-section counts only where the middle is grey paving
seen clearly (not trees, not shadow) and the edge shows on both sides within the search width
(an open paved area such as a car park has no edge). The route's width is the mean of its
cross-sections without the widest and narrowest TRIM of them (entrances, junctions, parked cars),
used for every way of the route - so a road keeps one width from end to end and across tiles.
Without enough cross-sections the OSM width stays.

Widths are measured in metres on the ground (lat/lon), so compressed parts of a map are measured
the same way, and then converted to blocks at each way.
"""

import numpy as np
import shapely
from shapely import contains_xy
from shapely.geometry import LineString, Polygon

from .region import _m_per_deg
from .sources import pavement

STATION_M = 4.0  # cross-sections along the road
STEP_M = 0.4  # samples across it (the photos have ~0.5 m pixels)
GAP_M = 0.8  # this much of another colour ends the road
END_M = 6.0  # no cross-sections this close to the ends of a way (junctions)
TRIM = 0.1  # share of the widest and of the narrowest cross-sections left out of the mean
MIN_STATIONS = 5
MIN_SHARE = 0.25  # of the cross-sections of the route that must count
# how far a colour may be from the middle's and still be the same paving
TOL = {"lum": 26.0, "warm": 9.0, "exg": 9.0, "sat": 9.0}


def routes(roads):
    """Lists of road indices, one per route (see the module doc). Only paved, drawn roads."""
    idx = [i for i, r in enumerate(roads) if r.surface in pavement.PAVED]
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ends = {}
    for i in idx:
        c = roads[i].line.coords
        for p in (c[0], c[-1]):
            ends.setdefault((round(p[0], 3), round(p[1], 3)), []).append(i)
    for at in ends.values():
        by_kind = {}
        for i in at:
            by_kind.setdefault(roads[i].kind, []).append(i)
        for same in by_kind.values():
            named = {}
            for i in same:
                if roads[i].name:
                    named.setdefault(roads[i].name, []).append(i)
            for g in named.values():
                for j in g[1:]:
                    parent[find(j)] = find(g[0])
            if len(same) == 2 and not roads[same[0]].name and not roads[same[1]].name:
                parent[find(same[1])] = find(same[0])
    groups = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _frame(lat0, lon0):
    m_lat, m_lon = _m_per_deg(lat0)
    return (lambda lat, lon: ((np.asarray(lon) - lon0) * m_lon, (np.asarray(lat) - lat0) * m_lat),
            lambda x, y: (lat0 + np.asarray(y) / m_lat, lon0 + np.asarray(x) / m_lon))


def _features(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return {"lum": (r + g + b) / 3, "warm": r - b, "exg": 2 * g - r - b, "sat": rgb.max(axis=-1) - rgb.min(axis=-1)}


def section_widths(road, region, src, z, corridor_m, buildings=()):
    """Widths in metres of the cross-sections of one way that count (possibly empty), and how
    many cross-sections there were. `buildings`: footprints near the way (block coordinates)."""
    xs, zs = np.asarray(road.line.coords).T
    lat, lon = region.to_latlon(xs, zs)
    to_m, to_ll = _frame(float(np.mean(lat)), float(np.mean(lon)))
    mx, my = to_m(lat, lon)
    polys = []
    for b in buildings:
        bx, bz = np.asarray(b.exterior.coords).T
        polys.append(Polygon(np.column_stack(to_m(*region.to_latlon(bx, bz)))))
    line = LineString(np.column_stack([mx, my]))
    if line.length < 2 * END_M + STATION_M:
        return np.zeros(0), 0
    ls = float(region.local_scale(float(np.mean(xs)), float(np.mean(zs))))
    osm_m = road.width * ls
    reach = osm_m / 2 + corridor_m
    d = np.arange(END_M, line.length - END_M + 1e-9, STATION_M)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, d))
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(d + 0.5, line.length)))
    q0 = shapely.get_coordinates(shapely.line_interpolate_point(line, np.maximum(d - 0.5, 0)))
    t = q - q0
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    s = np.arange(-reach, reach + 1e-9, STEP_M)  # across, metres from the centre line
    px = p[:, 0, None] + nrm[:, 0, None] * s[None, :]
    py = p[:, 1, None] + nrm[:, 1, None] * s[None, :]
    plat, plon = to_ll(px, py)
    rgb, have = pavement.sample_rgb(src, z, plat, plon)
    blocked = np.zeros(px.shape, dtype=bool)
    for b in polys:
        blocked |= contains_xy(b, px, py)
    f = _features(rgb)
    core = np.abs(s) <= max(STEP_M, min(osm_m / 4, 1.0))
    ok = have[:, core].all(axis=1) & ~blocked[:, core].any(axis=1)
    ref = {k: np.median(v[:, core], axis=1) for k, v in f.items()}
    ok &= (ref["lum"] >= 45) & (ref["exg"] < 16) & (ref["sat"] < 32)  # grey paving, not trees or shadow
    like = have & ~blocked & (f["exg"] < 16) & (f["sat"] < 32)
    for k, tol in TOL.items():
        like &= np.abs(f[k] - ref[k][:, None]) < tol
    c = len(s) // 2
    gap = max(1, int(round(GAP_M / STEP_M)))
    out = []
    for i in np.nonzero(ok)[0]:
        ext = []
        for side in (like[i, c:], like[i, c::-1]):
            miss = np.convolve(~side, np.ones(gap, int), "valid") >= gap  # gap samples in a row
            k = int(np.argmax(miss)) if miss.any() else -1
            ext.append(None if k < 0 else k * STEP_M)
        if None in ext:  # no edge within the search width: an open paved area, not a road edge
            continue
        out.append(ext[0] + ext[1])
    return np.asarray(out), len(d)


def route_width(widths, n_sections):
    """Trimmed mean of the cross-section widths of a route, or None if too few counted."""
    w = np.sort(np.asarray(widths, dtype=np.float64))
    if len(w) < max(MIN_STATIONS, MIN_SHARE * n_sections):
        return None
    k = int(len(w) * TRIM)
    return float(w[k:len(w) - k].mean())


def apply(roads, buildings, region, src, z, corridor_m, log=None):
    """Set one width per route from the photos. Returns (routes measured, routes kept as OSM)."""
    btree = shapely.STRtree([b.poly for b in buildings]) if buildings else None
    done = kept = 0
    for group in routes(roads):
        widths, n = [], 0
        for i in group:
            r = roads[i]
            if r.tunnel:
                continue
            near = [] if btree is None else [
                buildings[j].poly for j in btree.query(r.line.buffer(r.width / 2 + corridor_m / region.scale + 2))]
            w, k = section_widths(r, region, src, z, corridor_m, near)
            widths.extend(w.tolist())
            n += k
        width_m = route_width(widths, n)
        if width_m is None:
            kept += 1
            continue
        done += 1
        osm_m = max(roads[i].width * float(region.local_scale(*roads[i].line.interpolate(0.5, normalized=True).coords[0]))
                    for i in group)
        width_m = float(np.clip(width_m, 1.0, osm_m + 2 * corridor_m))
        for i in group:
            r = roads[i]
            c = r.line.interpolate(0.5, normalized=True)
            ls = max(float(region.local_scale(c.x, c.y)), region.scale)
            r.width = max(1, int(round(width_m / ls)))
            r.width_m = round(width_m, 2)
    if log:
        log(f"road widths from aerial photos: {done} routes measured, {kept} kept at OSM width")
    return done, kept
