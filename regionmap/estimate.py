"""Quick estimates for the dashboard: map size, disk, time, elevation range, recommended scale."""

import math
import shutil

from .region import Region, VerticalMap
from .sources import dem as demsrc

BYTES_PER_CHUNK = 1200  # measured: Fujisawa (forest + fields, sparse buildings), own writer
SEC_PER_TILE_3W = 0.95  # measured wall time per tile with 3 workers, including the DB write
MAX_SIDE_BLOCKS = 16000


def _side_m(bbox):
    s, w, n, e = bbox
    lat = math.radians((s + n) / 2)
    return (e - w) * 111320 * math.cos(lat), (n - s) * 110950


NICE = [1, 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50, 75, 100]


def _detail_scale(side_m, params, dem_name, reasons):
    features = params["features"]
    if (features["buildings"] or features["roads"]) and side_m <= 20000:
        reasons.append("建物と道路を形どおりにするため 1 m/ブロック")
        return 1.0
    res = 5.0 if dem_name == "gsi" else 30.0
    detail = max(1.0, round(res / 3))
    reasons.append(f"標高データの間隔 {res:g} m に合わせて {detail:g} m/ブロック")
    return detail


def recommend_scale_landmarks(region_dict, params, dem_name, budget_bytes):
    """Landmark map: the finest nice scale at which the laid-out world fits the limits."""
    from .landmap import LandmarkRegion
    reasons = []
    side = max(max(_side_m(l["bbox"])) for l in region_dict["landmarks"])
    detail = _detail_scale(side, params, dem_name, reasons)
    last = None
    for s in [v for v in NICE if v >= detail - 1e-9]:
        r = LandmarkRegion.from_dict({**region_dict, "scale": s, "vertical": None})
        last = s
        if max(r.size_blocks) <= MAX_SIDE_BLOCKS and r.tile_count() * 256 * BYTES_PER_CHUNK <= budget_bytes:
            break
    if last > detail:
        reasons.append(f"ワールドの大きさ(一辺 {MAX_SIDE_BLOCKS} ブロック / 容量 {budget_bytes / 1e9:.0f} GB)に収めるため")
    return float(last), reasons


def recommend_scale(bbox, params, dem_name, budget_bytes):
    """Return (metres per block, [reasons])."""
    wx, wz = _side_m(bbox)
    reasons = []
    detail = _detail_scale(max(wx, wz), params, dem_name, reasons)
    s_side = max(wx, wz) / MAX_SIDE_BLOCKS
    s_budget = math.sqrt(wx * wz * BYTES_PER_CHUNK / (256 * budget_bytes))
    s = max(detail, s_side, s_budget)
    if s > detail:
        reasons.append(f"ワールドの大きさ(一辺 {MAX_SIDE_BLOCKS} ブロック / 容量 {budget_bytes / 1e9:.0f} GB)に収めるため")
    s = next((v for v in NICE if v >= s - 1e-9), math.ceil(s))
    return float(s), reasons


def _union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _stats(dem_name, boxes):
    """Elevation statistics over several boxes (landmark maps), combined."""
    if len(boxes) == 1:
        return demsrc.elevation_stats(demsrc.coarse(dem_name, boxes[0]), boxes[0], n=96)
    st = [demsrc.elevation_stats(demsrc.coarse(dem_name, b, max_tiles=6), b, n=64) for b in boxes]
    ok = [s for s in st if s["valid"] > 0] or st
    return {"min": min(s["min"] for s in ok), "max": max(s["max"] for s in ok),
            "p50": float(sorted(s["p50"] for s in ok)[len(ok) // 2]), "p90": max(s["p90"] for s in ok),
            "p99": max(s["p99"] for s in ok), "valid": sum(s["valid"] for s in st) / len(st)}


def estimate(region_dict, params, workers=3, budget_bytes=5e9, max_seconds=6 * 3600, data_dir=None):
    if region_dict.get("mode") == "object":
        raise ValueError("オブジェクトモードはなくなりました。エリアマップで範囲を描いてください")
    landmarks_mode = region_dict.get("mode", "area") == "landmarks"
    if landmarks_mode:
        if not region_dict.get("landmarks"):
            raise ValueError("ランドマークマップでは、ランドマークを 1 つ以上指定してください")
        boxes = [tuple(l["bbox"]) for l in region_dict["landmarks"]]
        bbox = _union(boxes)
        region_dict = {**region_dict, "bbox": list(bbox)}
    else:
        bbox = tuple(region_dict["bbox"])
        boxes = [bbox]
    dem_name = params["terrain"].get("dem", "auto")
    if dem_name == "auto":
        dem_name = "gsi" if demsrc.in_japan(bbox) else "terrarium"
    stats = _stats(dem_name, boxes)
    if landmarks_mode:
        rec, reasons = recommend_scale_landmarks(region_dict, params, dem_name, budget_bytes)
    else:
        rec, reasons = recommend_scale(bbox, params, dem_name, budget_bytes)
    rd = dict(region_dict)
    scale = float(rd.get("scale") or rec)
    vmode = rd.get("vertical_mode", "auto")
    vm = rd.get("vertical") if isinstance(rd.get("vertical"), dict) else None
    if vmode == "auto" or not vm:
        v = VerticalMap.auto(stats["min"], stats["max"], m_per_block=scale)
    elif vmode == "linear":
        v = VerticalMap(base_elev=stats["min"], m_per_block=float(vm.get("m_per_block", scale)))
    else:
        v = VerticalMap(**vm)
    rd["scale"] = scale
    rd["vertical"] = v.to_dict()
    region = Region.from_dict(rd)
    wb, hb = region.size_blocks
    tiles = region.tile_count()
    chunks = tiles * 256
    est_bytes = chunks * BYTES_PER_CHUNK
    est_sec = tiles * SEC_PER_TILE_3W * 3 / max(1, workers)
    warnings = []
    if est_bytes > budget_bytes:
        warnings.append(f"推定容量 {est_bytes / 1e9:.1f} GB が上限 {budget_bytes / 1e9:.1f} GB を超えています")
    if est_sec > max_seconds:
        warnings.append(f"推定時間 {est_sec / 3600:.1f} 時間が上限 {max_seconds / 3600:.1f} 時間を超えています")
    if data_dir:
        free = shutil.disk_usage(data_dir).free
        if est_bytes * 2.5 > free:
            warnings.append(f"ディスクの空き({free / 1e9:.1f} GB)が足りない可能性があります")
    if dem_name == "terrarium" and scale < 10:
        warnings.append("この地域の標高データは約 30 m 間隔です。細かい縮尺では地形がなめらかに補間されます")
    y_lo, y_hi = float(v.y(stats["min"])), float(v.y(stats["max"]))
    if v.knee_lo < 1e8:
        warnings.append(f"高低差が大きいため、標高 {v.knee_lo:.0f} m より上を圧縮します(1 ブロック = {v.upper_m_per_block:.1f} m)")
    layout = region.layout_dict() if landmarks_mode else None
    if layout and layout["merged"]:
        warnings.append("実際の距離が「つなぎの幅」より近いランドマークは、間の土地ごと 1 つにまとめます: " +
                        " / ".join("・".join(g) for g in layout["merged"]))
    return {
        "size_blocks": [wb, hb], "tiles": tiles, "chunks": chunks, "bytes": est_bytes, "seconds": est_sec,
        "elevation": stats, "y_range": [y_lo, y_hi], "vertical": v.to_dict(), "dem": dem_name,
        "scale": scale, "recommended_scale": rec, "reasons": reasons, "warnings": warnings,
        "bounds": [region.X0, region.Z0, region.X1, region.Z1], "mode": region.mode, "layout": layout,
    }
