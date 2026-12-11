"""Install / update Bedrock Dedicated Server from Mojang's official download links.

The EULA must have been accepted by the user (the API checks that before calling us).
Kept on update: server.properties, permissions.json, allowlist.json, keys/, worlds/.
"""

import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import requests

from .manager import EXE, write_properties

LINKS_API = "https://net-secondary.web.minecraft-services.net/api/v1.0/download/links"
UA = {"User-Agent": "Mozilla/5.0 (RegionMap)"}
KEEP = {"server.properties", "permissions.json", "allowlist.json", "keys", "worlds"}
LAN_DEFAULTS = {"online-mode": "false", "allow-list": "false", "transport": "nethernet",
                "server-udp-ports": "19140-19149", "enable-lan-visibility": "true", "gamemode": "creative",
                "allow-cheats": "true", "view-distance": "16"}


def _kind():
    return "serverBedrockWindows" if sys.platform == "win32" else "serverBedrockLinux"


def _ver(url):
    m = re.search(r"bedrock-server-([0-9.]+)\.zip", url)
    return m.group(1) if m else None


def _vt(v):
    return tuple(int(x) for x in (v or "0").split("."))


def latest():
    r = requests.get(LINKS_API, timeout=30, headers=UA)
    r.raise_for_status()
    for link in r.json()["result"]["links"]:
        if link["downloadType"] == _kind():
            return {"url": link["downloadUrl"], "version": _ver(link["downloadUrl"])}
    raise RuntimeError("download link not found")


def check(current):
    lt = latest()
    return {"current": current, "latest": lt["version"], "url": lt["url"],
            "update_available": current is None or _vt(lt["version"]) > _vt(current)}


def install_or_update(cfg, bds, worlds=None, log=print):
    lt = latest()
    target = Path(cfg.bds_dir)
    cache = cfg.data / "cache" / "bds"
    cache.mkdir(parents=True, exist_ok=True)
    zpath = cache / Path(lt["url"]).name
    if not zpath.exists():
        tmp = zpath.with_suffix(".part")
        with requests.get(lt["url"], stream=True, timeout=120, headers=UA) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        tmp.replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.startswith("/") or ".." in n.split("/"):
                raise RuntimeError("unexpected path in BDS archive")
    fresh = not (target / EXE).exists()
    was_running = bds.state in ("running", "starting")
    active = bds.active_world()
    if not fresh and active and worlds is not None and worlds.exists(active):
        worlds.backup(active, "before-bds-update")
    if was_running and bds.stop() != "stopped":
        bds.stop(force=True)
    prev = cfg.data / "cache" / f"bds_prev_{time.strftime('%Y%m%d-%H%M%S')}"
    staging = Path(tempfile.mkdtemp(prefix="rm_bds_", dir=cfg.data))
    try:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(staging)
        target.mkdir(parents=True, exist_ok=True)
        if not fresh:
            prev.mkdir(parents=True)
            for p in list(target.iterdir()):
                if p.name not in KEEP:
                    shutil.move(str(p), prev / p.name)
        for p in staging.iterdir():
            if p.name in KEEP and (target / p.name).exists():
                continue  # keep the user's settings / worlds
            shutil.move(str(p), target / p.name)
        if sys.platform != "win32":
            (target / EXE).chmod(0o755)
        if fresh:
            write_properties(target / "server.properties", LAN_DEFAULTS)
            (target / "worlds").mkdir(exist_ok=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    ok = True
    if was_running or fresh:
        try:
            bds.version = None
            bds.start()
            ok = bds.wait_running(120)
            if ok and fresh:
                bds.command("serveridentity save")  # keep the same identity across restarts
        except Exception as ex:
            log(f"start failed: {ex}")
            ok = False
    if not ok and not fresh:  # roll back
        bds.stop(force=True)
        for p in list(target.iterdir()):
            if p.name not in KEEP:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        for p in prev.iterdir():
            shutil.move(str(p), target / p.name)
        if was_running:
            bds.start()
        raise RuntimeError("新しい版で起動できなかったため、元の版に戻しました")
    if prev.exists():
        shutil.rmtree(prev, ignore_errors=True)
    return {"ok": True, "version": lt["version"], "fresh": fresh}
