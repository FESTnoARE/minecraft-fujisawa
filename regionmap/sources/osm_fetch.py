"""Download OpenStreetMap features for a bbox from Overpass.

The bbox is covered by cells of a world-aligned grid (CELL_DEG). Each cell is cached on its own,
so overlapping areas reuse downloads and a failed job resumes with only the missing cells.
"""

import json
import math
import os
import time
from pathlib import Path

import requests

from .cachefile import atomic_write
from .http import RequestCancelled, ResponseTooLarge, get_response_bytes

CACHE = Path(os.environ.get("REGIONMAP_DATA", Path(__file__).resolve().parents[2] / "data")) / "osm"
ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.private.coffee/api/interpreter"]
UA = {"User-Agent": "RegionMap/0.1 (+local Minecraft map generator)"}
KEYS = ["highway", "building", "building:part", "waterway", "natural", "landuse", "leisure", "amenity",
        "railway", "man_made", "bridge", "power"]
QUERY_VERSION = 2
CELL_DEG = 0.05  # world-aligned grid; small cells keep Overpass queries light
MAX_ATTEMPTS = 14


class OverpassError(RuntimeError):
    pass


_preferred = [0]  # index of the endpoint that answered last


# Overpass admits queries by their *declared* resources: asking for 512 MiB gets refused (HTTP 504)
# whenever the server is busy, while a small declaration for a small cell is accepted.
QUERY_TIMEOUT = 90
QUERY_MAXSIZE = 64 * 1024 * 1024
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


class _TooBig(Exception):
    pass


def _query(s, w, n, e):
    b = f"{s},{w},{n},{e}"
    parts = "".join(f'nwr({b})["{k}"];' for k in KEYS)
    return f"[out:json][timeout:{QUERY_TIMEOUT}][maxsize:{QUERY_MAXSIZE}];({parts});out geom;"


def _query_places(s, w, n, e):
    """Named places (towns, villages, districts, hamlets ...): one point each."""
    return f'[out:json][timeout:{QUERY_TIMEOUT}];nwr({s},{w},{n},{e})["place"]["name"];out center tags;'


# what is fetched: (query, cache folder); the folders are versioned with their query
LAYERS = {"features": (_query, f"v{QUERY_VERSION}"), "places": (_query_places, "places1")}


def cells(bbox):
    """World-aligned grid cells (i, j) covering bbox."""
    s, w, n, e = bbox
    i0, i1 = math.floor(s / CELL_DEG), math.ceil(n / CELL_DEG)
    j0, j1 = math.floor(w / CELL_DEG), math.ceil(e / CELL_DEG)
    return [(i, j) for i in range(i0, i1) for j in range(j0, j1)]


def cell_bbox(i, j):
    return (round(i * CELL_DEG, 6), round(j * CELL_DEG, 6), round((i + 1) * CELL_DEG, 6), round((j + 1) * CELL_DEG, 6))


def cell_path(i, j, layer="features"):
    return CACHE / LAYERS[layer][1] / f"{i}_{j}.json"


def fetch(bbox, progress=None, cancel=None, max_age_days=None, log=None, layer="features"):
    """Return merged Overpass JSON for bbox; downloads only cells that are not cached."""
    cl = cells(bbox)
    elements, seen, stamp = [], set(), None
    todo = [c for c in cl if not _fresh(cell_path(*c, layer), max_age_days)]
    if log and todo:
        log(f"OSM: {len(cl)} cells, {len(cl) - len(todo)} cached, downloading {len(todo)}")
    if layer == "places" and todo:  # sparse: one request for all missing cells, then split by cell
        _fetch_places_once(todo, log=log, cancel=cancel)
        todo = []
    for k, c in enumerate(todo):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        data = _fetch_split(cell_bbox(*c), log=log, cancel=cancel, layer=layer)
        atomic_write(cell_path(*c, layer), json.dumps(data))
        if progress:
            progress(k + 1, len(todo))
        time.sleep(1.0)  # be gentle: public Overpass servers allow only a few queries at a time
    for c in cl:
        data = json.loads(cell_path(*c, layer).read_text(encoding="utf-8"))
        stamp = data.get("osm3s", {}).get("timestamp_osm_base", stamp)
        for el in data.get("elements", []):
            key = (el["type"], el["id"])
            if key not in seen:
                seen.add(key)
                elements.append(el)
    return {"version": 0.6, "generator": "regionmap",
            "osm3s": {"timestamp_osm_base": stamp,
                      "copyright": "The data included in this document is from www.openstreetmap.org. "
                                   "The data is made available under ODbL."},
            "elements": elements}


def _fetch_places_once(todo, log=None, cancel=None):
    boxes = [cell_bbox(*c) for c in todo]
    whole = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    data = _fetch_cell(whole, log=log, cancel=cancel, layer="places")
    for c, (s, w, n, e) in zip(todo, boxes):
        els = []
        for el in data.get("elements", []):
            lat = el.get("lat", el.get("center", {}).get("lat"))
            lon = el.get("lon", el.get("center", {}).get("lon"))
            if lat is not None and s <= lat < n and w <= lon < e:
                els.append(el)
        atomic_write(cell_path(*c, "places"), json.dumps({"osm3s": data.get("osm3s", {}), "elements": els}))


def _fresh(p, max_age_days):
    if not p.exists():
        return False
    return max_age_days is None or time.time() - p.stat().st_mtime < max_age_days * 86400


def _fetch_split(cell, log=None, cancel=None, depth=0, layer="features"):
    """Fetch a cell; if it is too dense for the declared memory, fetch its four quarters."""
    try:
        return _fetch_cell(cell, log=log, cancel=cancel, layer=layer)
    except _TooBig:
        if depth >= 3:
            raise OverpassError(f"OSM のデータが多すぎて取得できません: {cell}")
        s, w, n, e = cell
        ms, mw = (s + n) / 2, (w + e) / 2
        out = {"elements": [], "osm3s": {}}
        seen = set()
        for q in ((s, w, ms, mw), (s, mw, ms, e), (ms, w, n, mw), (ms, mw, n, e)):
            d = _fetch_split(q, log=log, cancel=cancel, depth=depth + 1, layer=layer)
            out["osm3s"] = d.get("osm3s", out["osm3s"])
            for el in d.get("elements", []):
                k = (el["type"], el["id"])
                if k not in seen:
                    seen.add(k)
                    out["elements"].append(el)
        return out


def _fetch_cell(cell, log=None, cancel=None, layer="features"):
    q = LAYERS[layer][0](*cell)
    errors = []
    idx = _preferred[0]
    for attempt in range(MAX_ATTEMPTS):
        url = ENDPOINTS[idx]
        try:
            status, body = get_response_bytes(
                requests.post, url, data={"data": q}, headers=UA, cancel=cancel,
                timeout=(10, 15), max_bytes=MAX_RESPONSE_BYTES,
            )
            if status == 200:
                data = json.loads(body.decode("utf-8"))
                remark = data.get("remark", "")
                if "out of memory" in remark or "Query run out of memory" in remark:
                    if log:
                        log("OSM: このセルはデータが多いので 4 つに分けて取得します")
                    raise _TooBig()
                if "runtime error" in remark or "Query timed out" in remark:
                    raise ValueError(remark[:120])
                _preferred[0] = idx
                return data
            errors.append(f"{url.split('/')[2]}: HTTP {status}")
        except RequestCancelled:
            raise
        except ResponseTooLarge as ex:
            raise OverpassError("OpenStreetMap の応答サイズが上限を超えました。") from ex
        except (requests.RequestException, ValueError) as ex:
            errors.append(f"{url.split('/')[2]}: {type(ex).__name__}")
        if log:
            log(f"OSM: {errors[-1]} - retrying ({attempt + 1}/{MAX_ATTEMPTS})")
        if "429" in errors[-1]:
            wait = min(120, 30 * (1 + attempt // len(ENDPOINTS)))  # rate limit: same server, wait
        else:
            idx = (idx + 1) % len(ENDPOINTS)  # overloaded / timed out: try the next server
            wait = min(90, 5 * (1 + attempt // len(ENDPOINTS)))
        for _ in range(int(wait)):
            if cancel is not None and cancel.wait(1):
                raise InterruptedError("cancelled")
            if cancel is None:
                time.sleep(1)
    raise OverpassError("OpenStreetMap のデータ取得サーバー(Overpass)が混雑していて取得できませんでした。"
                        "取得できた分は保存してあるので、しばらくしてからジョブを「再開」してください。"
                        f"(最後のエラー: {'; '.join(errors[-3:])})")


PLACE_RANK = {"city": 5, "town": 4, "village": 3, "suburb": 3, "borough": 3, "quarter": 2, "neighbourhood": 1,
              "hamlet": 1, "isolated_dwelling": 0, "locality": 0, "island": 2, "islet": 0, "square": 0}


def places(bbox, progress=None, cancel=None, log=None):
    """Named places in bbox: [{"lat", "lon", "name", "place", "rank"}] (rank: 5 = city ... 0 = locality)."""
    data = fetch(bbox, progress=progress, cancel=cancel, log=log, layer="places")
    out = []
    for el in data["elements"]:
        t = el.get("tags", {})
        kind = t.get("place")
        if kind not in PLACE_RANK:
            continue
        lat, lon = (el["lat"], el["lon"]) if "lat" in el else (el.get("center", {}).get("lat"), el.get("center", {}).get("lon"))
        if lat is None:
            continue
        out.append({"lat": lat, "lon": lon, "name": t.get("name:ja") or t["name"], "place": kind,
                    "rank": PLACE_RANK[kind]})
    return out
