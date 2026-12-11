"""Application settings (data folder, network, limits) stored in <data>/config.json."""

import hashlib
import json
import os
import secrets
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AppConfig:
    data_dir: str = str(ROOT / "data")
    bds_dir: str = str(ROOT / "server")
    host: str = "0.0.0.0"  # LAN; "127.0.0.1" = this PC only
    port: int = 8765
    token_hash: str = ""
    workers: int = 3
    budget_bytes: float = 5e9
    max_seconds: float = 6 * 3600
    backup_keep: int = 7
    backup_interval_h: float = 6.0
    autostart_server: bool = True
    tile_url: str = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    language: str = "ja"
    # public map page (publicmap.py): its own port, so only the map goes out to the internet
    map_on: bool = True
    map_port: int = 8766
    map_passphrase: str = ""  # shared, shown in the game (made on the first start)
    map_url: str = ""  # address players open (internet / tunnel); empty = this PC's LAN address
    extra: dict = field(default_factory=dict)

    @property
    def data(self):
        return Path(self.data_dir)

    @property
    def path(self):
        return self.data / "config.json"

    def save(self):
        self.data.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    @classmethod
    def load(cls, data_dir=None):
        data = Path(data_dir or os.environ.get("REGIONMAP_DATA") or ROOT / "data")
        p = data / "config.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
            cfg = cls(**known)
            cfg.data_dir = str(data)
        else:
            cfg = cls(data_dir=str(data))
        return cfg

    # --- map passphrase: short, easy to type on a phone, no look-alike characters
    def new_map_passphrase(self):
        alphabet = "abcdefghjkmnpqrstuvwxyz23456789"
        self.map_passphrase = "".join(secrets.choice(alphabet) for _ in range(6))
        self.save()
        return self.map_passphrase

    # --- token
    def new_token(self):
        tok = secrets.token_urlsafe(24)
        self.token_hash = hash_token(tok)
        self.save()
        tf = self.data / "token.txt"
        tf.write_text(tok, encoding="utf-8")
        try:
            os.chmod(tf, 0o600)
        except OSError:
            pass
        return tok

    def check_token(self, tok):
        return bool(tok) and bool(self.token_hash) and secrets.compare_digest(hash_token(tok), self.token_hash)

    def token_plain(self):
        tf = self.data / "token.txt"
        return tf.read_text(encoding="utf-8").strip() if tf.exists() else None


def hash_token(tok):
    return hashlib.sha256(("regionmap:" + tok).encode()).hexdigest()
