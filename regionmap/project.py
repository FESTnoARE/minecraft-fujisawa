"""Project = region + parameters + game settings, stored as JSON (schema versioned)."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import params as P
from .region import Region

DEFAULT_GAME = {
    "properties": {"server-name": "RegionMap Server", "gamemode": "creative", "force-gamemode": "false",
                   "difficulty": "easy", "allow-cheats": "true", "max-players": "10",
                   "view-distance": "16", "tick-distance": "4", "player-idle-timeout": "30"},
    "gamerules": {"showCoordinates": True},  # where am I: coordinates on screen (the area name: mappack.py)
    "default_permission": "member",
    "players": {},  # name -> visitor | member | operator
    "banned": [],
    "lan_workaround": True,  # online-mode=false for console LAN joins (BDS-23108)
    "udp_ports": "19140-19149",  # NetherNet gameplay ports (1 player per port: BDS-23121)
    "public_mapping": "",  # optional "[ip:]ext:int" for internet hosting (after BDS-23108 is fixed)
}


@dataclass
class Project:
    name: str
    region: Region
    params: dict = field(default_factory=dict)  # full (resolved) parameters
    preset: str = "satoyama"
    game: dict = field(default_factory=lambda: P.merge(DEFAULT_GAME, {}))
    sources: dict = field(default_factory=dict)  # osm cache path etc.

    def to_dict(self):
        return {"schema": P.SCHEMA, "name": self.name, "region": self.region.to_dict(), "preset": self.preset,
                "params": P.diff(self.params, P.resolve(None, self.preset)), "game": self.game,
                "sources": self.sources}

    @classmethod
    def from_dict(cls, d):
        d = migrate(d)
        preset = d.get("preset", "satoyama")
        return cls(name=d["name"], region=Region.from_dict(d["region"]), preset=preset,
                   params=P.resolve(d.get("params"), preset), game=P.merge(DEFAULT_GAME, d.get("game")),
                   sources=d.get("sources", {}))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def migrate(d):
    """Upgrade older project files to the current schema."""
    v = d.get("schema", 1)
    if v > P.SCHEMA:
        raise ValueError(f"project schema {v} is newer than this app ({P.SCHEMA})")
    return d
