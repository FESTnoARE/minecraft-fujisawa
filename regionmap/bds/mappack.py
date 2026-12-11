"""Behaviour pack of a world for the maps (Script API, runs in BDS - nothing to install on the
players' devices):

- the area name ("現在地: 藤沢町 砂子田 付近") in the action bar of every player in the overworld
- the public map's address and passphrase in the chat when a player joins
- every 2 s one line "RMPOS [{"n", "x", "y", "z", "d", "r"}, ...]" in the server output with where
  the players are; the app keeps it for the public map (manager.py) instead of logging it

Written into the world folder before BDS starts (manager.on_before_start), with the world's place
names (mapview.py) and the current passphrase; a stable pack id, the version follows the content.
"""

import hashlib
import json
from pathlib import Path

PACK_DIR = "regionmap_map"
PACK_UUID = "6f0d3c2e-5b1a-4f4e-9a57-3f1c2d4b8e01"
MODULE_UUID = "a2c9e4b7-8d16-4c0b-b3f5-7e2a9d1c6f40"
# @minecraft/server version for the scripts; BDS refuses a pack that asks for one it lacks
SERVER_API = "2.0.0"

SCRIPT = r"""import { world, system } from "@minecraft/server";

const PLACES = __PLACES__;  // [x, z, name, kind, rank]
const MAP = __MAP__;        // {url, passphrase} or null

function nearest(list, x, z, limit) {
  let best = null, bd = Infinity;
  for (const p of list) { const d = Math.hypot(p[0] - x, p[1] - z); if (d < bd) { bd = d; best = p; } }
  return best && (limit === undefined || bd <= limit) ? best : null;
}
const BIG = PLACES.filter(p => p[4] >= 3), SMALL = PLACES.filter(p => p[4] < 3);
function areaName(x, z) {
  return [nearest(BIG, x, z), nearest(SMALL, x, z, 1500)].filter(p => p).map(p => p[2]).join(" ");
}

system.runInterval(() => {
  const rows = [];
  for (const p of world.getAllPlayers()) {
    const l = p.location, d = p.dimension.id;
    rows.push({ n: p.name, x: Math.round(l.x * 10) / 10, y: Math.round(l.y * 10) / 10, z: Math.round(l.z * 10) / 10,
                d, r: Math.round(p.getRotation().y) });
    if (d === "minecraft:overworld" && PLACES.length) {
      const a = areaName(l.x, l.z);
      if (a) p.onScreenDisplay.setActionBar(`現在地: ${a} 付近`);
    }
  }
  console.log("RMPOS " + JSON.stringify(rows));
}, 40);

world.afterEvents.playerSpawn.subscribe(ev => {
  if (!ev.initialSpawn || !MAP) return;
  const p = ev.player;
  system.runTimeout(() => {
    p.sendMessage(`§a[全体地図]§r ${MAP.url}`);
    p.sendMessage(`§a[全体地図]§r 合言葉: §e${MAP.passphrase}§r (スマホなどで開いて入力)`);
  }, 60);
});

console.log("RMMAP ready");
"""


def script(places, map_info):
    return (SCRIPT.replace("__PLACES__", json.dumps([list(p)[:5] for p in places], ensure_ascii=False))
            .replace("__MAP__", json.dumps(map_info, ensure_ascii=False)))


def write(world_dir, places, map_info, api=SERVER_API):
    """Write the pack into the world and register it (world_behavior_packs.json)."""
    world_dir = Path(world_dir)
    js = script(places, map_info)
    h = int(hashlib.sha256((js + api).encode()).hexdigest()[:6], 16) % 10000
    version = [1, 0, h]
    root = world_dir / "behavior_packs" / PACK_DIR
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    manifest = {"format_version": 2,
                "header": {"name": "RegionMap 地図", "description": "現在地の表示と全体地図", "uuid": PACK_UUID,
                           "version": version, "min_engine_version": [1, 21, 0]},
                "modules": [{"type": "script", "language": "javascript", "uuid": MODULE_UUID, "version": version,
                             "entry": "scripts/main.js"}],
                "dependencies": [{"module_name": "@minecraft/server", "version": api}]}
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (root / "scripts" / "main.js").write_text(js, encoding="utf-8")
    reg = world_dir / "world_behavior_packs.json"
    try:
        packs = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else []
    except ValueError:
        packs = []
    packs = [p for p in packs if p.get("pack_id") != PACK_UUID] + [{"pack_id": PACK_UUID, "version": version}]
    reg.write_text(json.dumps(packs, indent=1), encoding="utf-8")
    return version
