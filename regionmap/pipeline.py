"""End-to-end generation: data -> features -> tiles (parallel) -> staged records -> world / preview."""

import itertools
import json
import multiprocessing as mp
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import generate, osm
from .blocks import COLORS
from .project import Project
from .sources import dem as demsrc
from .sources import osm_fetch
from .writer import Stager, commit

PREVIEW_DIV = 4  # preview pixels per block divisor stored per tile


class Cancelled(Exception):
    pass


def make_dem(project):
    name = project.params["terrain"].get("dem") or project.sources.get("dem") or "auto"
    if name == "auto" and project.sources.get("dem"):
        name = project.sources["dem"]
    return demsrc.make(name, project.region.bbox)


def load_osm(project, progress=None, cancel=None, log=None):
    src = project.sources.get("osm")
    if src and Path(src).exists() and project.region.mode == "area":
        return json.loads(Path(src).read_text(encoding="utf-8"))
    return osm_fetch.fetch(project.region.bbox, progress=progress, cancel=cancel, log=log)


def _want_gsi(project, bbox):
    return ("gsi" in project.params["buildings"].get("sources", []) and project.params["features"]["buildings"]
            and demsrc.in_japan(bbox))


def _places(project, log, cancel):
    """Place names inside the map, for the web map, the map wall and the area name in the game."""
    from .sources import osm_fetch
    reg = project.region
    try:
        ps = osm_fetch.places(reg.bbox, cancel=cancel, log=log)
    except osm_fetch.OverpassError as ex:  # names are optional: the map works without them
        log(f"place names skipped: {ex}")
        return []
    if not ps:
        return []
    x, z = reg.to_block(np.array([p["lat"] for p in ps]), np.array([p["lon"] for p in ps]))
    out = []
    for p, xi, zi in zip(ps, x, z):
        if reg.X0 <= xi < reg.X1 and reg.Z0 <= zi < reg.Z1 and bool(reg.in_shape(xi, zi)):
            out.append((float(xi), float(zi), p["name"], p["place"], p["rank"]))
    log(f"place names: {len(out)}")
    return out


def _pavement(project, f, log, cancel):
    """One width per paved road route, measured on the finest photos along the roads (downloaded
    now; roadwidth.py). Runs before buildings are fitted around the roads. {"src", "z"} or None."""
    pp = project.params.get("pavement", {})
    if not (pp.get("aerial") and project.params["features"]["roads"] and f.roads):
        return None
    from .sources import pavement
    src = pavement.source(project.region.fetch_boxes(), pp.get("source", "auto"))
    if src is None:
        log("paved road shapes: no sub-metre aerial photos here, OSM widths used")
        return None
    corridor = float(pp.get("corridor_m", 6))
    z, tiles = pavement.plan(f.roads, project.region, src, corridor, int(pp.get("max_tiles", 20000)))
    if z is None:
        log("paved road shapes: too many photo tiles, OSM widths used")
        return None
    try:
        n = pavement.prefetch(src, z, tiles, cancel=cancel, progress=lambda i, k: log(f"道路の航空写真の取得 {i}/{k}"))
    except OSError as ex:  # photos are optional: generate without them
        log(f"paved road shapes skipped: {ex}")
        return None
    log(f"paved road shapes: {src} zoom {z}, {len(tiles)} tiles ({n} downloaded)")
    from . import roadwidth
    roadwidth.apply(f.roads, f.buildings, project.region, src, z, corridor, log=log)
    if project.region.mode == "area":  # poles and lights stand beside the road at its new width
        L = osm.Loader(project.region, project.params)
        f.poles.clear()
        f.lights.clear()
        osm._make_poles(f, L, project.params)
        osm._make_lights(f, L, project.params)
    return {"src": src, "z": z}


def _prepare_landmarks(project, dem, log, cancel):
    """Landmark map: synthesised terrain grid, per-landmark OSM / buildings, connecting roads."""
    from . import landmap
    reg = project.region
    lay = reg.layout_dict()
    if lay["merged"]:
        log("近いランドマークをまとめました: " + " / ".join("・".join(g) for g in lay["merged"]))
    field = landmap.build_field(reg, dem, log=log)
    views = reg.views()
    datasets, fps = [], []
    for k, v in enumerate(views):
        datasets.append(osm_fetch.fetch(v.bbox, progress=lambda i, n: log(f"OSM の取得 {v.name} {i}/{n}"),
                                        cancel=cancel, log=log))
        if _want_gsi(project, v.bbox):
            from .sources import gsi_buildings
            fps.append(gsi_buildings.footprints(v.bbox, cancel=cancel,
                                                progress=lambda i, n: log(f"国土地理院の建物データの取得 {v.name} {i}/{n}")))
        else:
            fps.append([])
    log(f"OSM elements: {sum(len(d['elements']) for d in datasets)} ({len(views)} areas)")
    f = osm.load_landmarks(datasets, reg, project.params, footprints=fps, log=log)
    landmap.add_cover(field, reg, f)
    ctx = generate.Context(reg, project.params, None, dem, field)
    if project.params["landmap"]["roads"] and project.params["features"]["roads"]:
        n = landmap.connect_roads(f, reg, project.params, ctx.ground_at)
        log(f"connecting roads: {n} pieces")
    if project.params["features"]["roads"]:
        j, t = landmap.extend_dead_ends(f, reg, project.params)
        log(f"roads at landmark edges: {j} joined to connecting roads, {t} continue as tracks")
    return f, field, ctx


def prepare(project, job_dir, log=print, cancel=None):
    """Download/parse data and pickle the finished features for the workers."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    fpath = job_dir / "features.pkl"
    if fpath.exists():
        return fpath
    dem = make_dem(project)
    dem.cancel = cancel
    log(f"elevation source: {dem.name}")
    field = None
    if project.region.mode == "landmarks":
        f, field, ctx = _prepare_landmarks(project, dem, log, cancel)
    else:
        data = load_osm(project, progress=lambda i, n: log(f"OSM の取得 {i}/{n}"), cancel=cancel, log=log)
        log(f"OSM elements: {len(data['elements'])}")
        f = osm.load(data, project.region, project.params)
        if _want_gsi(project, project.region.bbox):
            from .sources import gsi_buildings
            fps = gsi_buildings.footprints(project.region.bbox, cancel=cancel,
                                           progress=lambda i, n: log(f"国土地理院の建物データの取得 {i}/{n}"))
            added = osm.add_gsi_buildings(f, fps, project.region, project.params)
            log(f"GSI buildings: {len(fps)} footprints, {added} added (others overlap OSM)")
        ctx = generate.Context(project.region, project.params, None, dem)
        f.places = _places(project, log, cancel)
    pave = _pavement(project, f, log, cancel)
    osm.finish(f, project.region, project.params, ctx.ground_at)
    aer = None
    lcp = project.params.get("landcover", {})
    if lcp.get("aerial"):
        from .sources import aerial
        boxes = project.region.fetch_boxes()
        src, z = aerial.plan(boxes, project.region.scale, lcp.get("source", "auto"), int(lcp.get("max_tiles", 1500)))
        try:
            n = aerial.prefetch(src, z, boxes, cancel=cancel,
                                progress=lambda i, k: log(f"航空写真の取得と判定 {i}/{k}"))
            aer = {"src": src, "z": z}
            log(f"aerial land cover: {src} zoom {z}, {n} tiles")
        except (OSError, RuntimeError) as ex:  # photos are optional: generate without them
            log(f"aerial land cover skipped: {ex}")
    log(f"features: roads {len(f.roads)}, buildings {len(f.buildings)}, waterways {len(f.waterways)}, "
        f"water {len(f.water)}, sea {len(f.sea)}, towers {len(f.towers)}, poles {len(f.poles)}")
    tmp = fpath.with_suffix(".part")
    with open(tmp, "wb") as fh:
        pickle.dump({"features": f, "dem": dem.name, "field": field, "aerial": aer, "pavement": pave},
                    fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(fpath)
    return fpath


_CTX = None


def _init(project_dict, features_path):
    global _CTX
    project = Project.from_dict(project_dict)
    with open(features_path, "rb") as fh:
        d = pickle.load(fh)
    dem = demsrc.make(d["dem"], project.region.bbox)
    _CTX = generate.Context(project.region, project.params, osm.Index(d["features"]), dem, d.get("field"),
                            d.get("aerial"))


def load_field(features_path):
    with open(features_path, "rb") as fh:
        return pickle.load(fh).get("field")


def _work(t):
    from . import mapview
    vol, top_y, top_b = generate.build_tile(t[0], t[1], _CTX)
    return (t, vol, top_y[::PREVIEW_DIV, ::PREVIEW_DIV].astype(np.int16), top_b[::PREVIEW_DIV, ::PREVIEW_DIV],
            mapview.render_tile(top_y, top_b))


def load_places(features_path):
    with open(features_path, "rb") as fh:
        return getattr(pickle.load(fh)["features"], "places", [])


def spawn_point(project, ctx_dem=None, field=None):
    sp = project.params["world"].get("spawn")
    reg = project.region
    if sp:
        x, z = reg.to_block(sp[0], sp[1])
    else:
        x, z = reg.default_spawn()
    dem = ctx_dem or make_dem(project)
    ctx = generate.Context(reg, project.params, None, dem, field)
    y = int(round(float(ctx.ground_at(np.array([x]), np.array([z]))[0]))) + 3
    return int(np.floor(x)), y, int(np.floor(z))


def run(project, job_dir, world_path=None, area=None, workers=3, preview=True, log=print,
        progress=None, cancel=None, level_name=None, before_commit=None, after_commit=None):
    """Generate `area` (default: whole region). Resumable: finished tiles are kept in job_dir."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "project.json").write_text(json.dumps(project.to_dict(), ensure_ascii=False), encoding="utf-8")
    t_start = time.time()
    fpath = prepare(project, job_dir, log=log, cancel=cancel)
    tiles = project.region.tiles(area)
    stager = Stager(job_dir / "stage", project.params["world"]["biome_id"]) if world_path else None
    pdir = job_dir / "preview"
    pdir.mkdir(exist_ok=True)
    from . import mapview
    wdir = job_dir / "web"  # map image per tile (mapview.py)
    wdir.mkdir(exist_ok=True)

    def done(t):
        ok = (pdir / f"{t[0]}_{t[1]}.npz").exists() or not preview
        return ok and (stager is None or stager.done(*t)) and (wdir / mapview.tile_name(*t)).exists()

    todo = [t for t in tiles if not done(t)]
    log(f"tiles: {len(tiles)} total, {len(tiles) - len(todo)} already done, {len(todo)} to build")
    n_done = len(tiles) - len(todo)
    if progress:
        progress(n_done, len(tiles), None)
    t0 = time.time()
    if todo:
        # ProcessPoolExecutor (not Pool): a failing worker initialiser raises BrokenProcessPool
        # instead of respawning workers forever.
        ex = ProcessPoolExecutor(max_workers=max(1, workers), mp_context=mp.get_context("spawn"),
                                 initializer=_init, initargs=(project.to_dict(), str(fpath)))
        try:
            pending = set()
            it = iter(todo)
            for t in itertools.islice(it, max(1, workers) * 2):
                pending.add(ex.submit(_work, t))
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    t, vol, ty, tb, web = fut.result()
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.add(ex.submit(_work, nxt))
                    if stager:
                        stager.stage(t[0], t[1], vol)
                    np.savez_compressed(pdir / f"{t[0]}_{t[1]}.npz", y=ty, b=tb)
                    (wdir / mapview.tile_name(*t)).write_bytes(web)
                    n_done += 1
                    el = time.time() - t0
                    built = n_done - (len(tiles) - len(todo))
                    eta = el / built * (len(tiles) - n_done) if built else None
                    if progress:
                        progress(n_done, len(tiles), eta, t)
        except BrokenProcessPool as e:
            raise RuntimeError("生成用のプロセスが異常終了しました(メモリ不足やデータの破損の可能性があります)") from e
        finally:
            procs = list((getattr(ex, "_processes", None) or {}).values())
            ex.shutdown(wait=False, cancel_futures=True)
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
    result = {"tiles": len(tiles), "seconds": round(time.time() - t_start, 1)}
    if preview:
        img = compose_preview(project, tiles, pdir)
        img.save(job_dir / "preview.png")
        result["preview"] = str(job_dir / "preview.png")
        result["preview_area"] = _tiles_area(tiles)
        result["preview_bounds"] = area_bounds(project.region, result["preview_area"])
    if world_path:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        spawn = spawn_point(project, field=load_field(fpath))
        if before_commit:
            before_commit()
        try:
            log("writing world database ...")
            stats = commit(world_path, stager, spawn=spawn, level_name=level_name, new_terrain=area is None)
        finally:
            if after_commit:
                after_commit()
        result.update({"world": str(world_path), "spawn": spawn, "db": stats})
        try:  # the web map of the world (public map page, map wall); the world is fine without it
            log("building the web map ...")
            meta = mapview.build(world_path, wdir, project.region, tiles, load_places(fpath), spawn, level_name or "")
            result["map"] = {"places": len(meta["places"]), "zmax": meta["zmax"]}
        except Exception as ex:
            log(f"web map skipped: {type(ex).__name__}: {ex}")
        shutil.rmtree(job_dir / "stage", ignore_errors=True)
    log(f"done in {result['seconds']}s")
    return result


def area_bounds(region, area):
    """Approximate lat/lon bounds [[s, w], [n, e]] of a block area."""
    x0, z0, x1, z1 = area
    xs = np.array([x0, x1, x0, x1, (x0 + x1) / 2, (x0 + x1) / 2, x0, x1])
    zs = np.array([z0, z0, z1, z1, z0, z1, (z0 + z1) / 2, (z0 + z1) / 2])
    lat, lon = region.to_latlon(xs, zs)
    return [[float(lat.min()), float(lon.min())], [float(lat.max()), float(lon.max())]]


def _tiles_area(tiles):
    xs = [t[0] for t in tiles]
    zs = [t[1] for t in tiles]
    return [min(xs), min(zs), max(xs) + generate.T, max(zs) + generate.T]


def compose_preview(project, tiles, pdir, div=PREVIEW_DIV):
    x0, z0, x1, z1 = _tiles_area(tiles)
    n = generate.T // div
    w, h = (x1 - x0) // div, (z1 - z0) // div
    rgb = np.zeros((w, h, 3), dtype=np.float32)
    hy = np.zeros((w, h), dtype=np.float32)
    lut = np.array(COLORS, dtype=np.float32)
    for tx, tz in tiles:
        p = pdir / f"{tx}_{tz}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        sx, sz = (tx - x0) // div, (tz - z0) // div
        rgb[sx:sx + n, sz:sz + n] = lut[d["b"]]
        hy[sx:sx + n, sz:sz + n] = d["y"]
    dx = np.gradient(hy, axis=0) / div
    dz = np.gradient(hy, axis=1) / div
    shade = np.clip(1.0 - 0.5 * (dx + dz), 0.45, 1.4)[..., None]
    img = np.clip(rgb * shade, 0, 255).astype(np.uint8).transpose(1, 0, 2)
    return Image.fromarray(img)
