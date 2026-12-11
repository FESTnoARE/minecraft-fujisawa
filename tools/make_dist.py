"""Build the distribution packages (Linux x86_64 / arm64, Windows x86_64).

    .venv/bin/python tools/make_dist.py            # -> dist/RegionMap-<ver>-<os>-<arch>.(tar.gz|zip)

Needs Go (for the launcher) on PATH or in ~/.local/go/bin. uv binaries are downloaded from the
official GitHub release and checked against their published SHA-256.
"""

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
CACHE = DIST / "cache"
UV_VERSION = "0.13.0"
TARGETS = [
    ("linux", "amd64", "x86_64-unknown-linux-gnu", "tar.gz"),
    ("linux", "arm64", "aarch64-unknown-linux-gnu", "tar.gz"),
    ("windows", "amd64", "x86_64-pc-windows-msvc", "zip"),
]
INCLUDE = ["regionmap", "build_region.py", "pyproject.toml", "uv.lock", "README.md"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache"}


def go():
    for p in (shutil.which("go"), str(Path.home() / ".local/go/bin/go")):
        if p and Path(p).exists():
            return p
    sys.exit("Go が見つかりません")


def fetch(url, dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r, open(dest.with_suffix(".part"), "wb") as f:
            shutil.copyfileobj(r, f)
        dest.with_suffix(".part").replace(dest)
    return dest


def uv_binary(triple, ext):
    name = f"uv-{triple}.{ext}"
    base = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/"
    arc = fetch(base + name, CACHE / f"uv-{UV_VERSION}" / name)
    want = urllib.request.urlopen(base + name + ".sha256", timeout=60).read().decode().split()[0]
    got = hashlib.sha256(arc.read_bytes()).hexdigest()
    if got != want:
        sys.exit(f"checksum mismatch for {name}")
    files = {}
    if ext == "zip":
        with zipfile.ZipFile(arc) as z:
            for n in z.namelist():
                if Path(n).name in ("uv.exe", "uvx.exe"):
                    files[Path(n).name] = z.read(n)
    else:
        with tarfile.open(arc) as t:
            for m in t.getmembers():
                if Path(m.name).name in ("uv", "uvx"):
                    files[Path(m.name).name] = t.extractfile(m).read()
    return files


def notices():
    """Third-party licence summary from the locked environment."""
    lines = ["RegionMap が利用している第三者のソフトウェアとデータ", "=" * 40, ""]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    for pkg in sorted(lock.get("package", []), key=lambda p: p["name"]):
        name = pkg["name"]
        if name == "regionmap":
            continue
        try:
            md = metadata.metadata(name)
            lic = md.get("License-Expression") or (md.get("License") or "").splitlines()[0][:80] or \
                next((c.split("::")[-1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License")), "?")
            home = md.get("Home-page") or ""
        except metadata.PackageNotFoundError:
            lic, home = "(dev only / not installed here)", ""
        lines.append(f"- {name} {pkg.get('version', '')}: {lic} {home}".rstrip())
    lines += ["", "- Leaflet 1.9.4: BSD-2-Clause (regionmap/app/static/vendor/leaflet/LICENSE)",
              f"- uv {UV_VERSION}: MIT OR Apache-2.0 (https://github.com/astral-sh/uv)",
              "- Go standard library (launcher): BSD-3-Clause (https://go.dev/LICENSE)",
              "", "データ:", "- OpenStreetMap: © OpenStreetMap contributors, ODbL 1.0",
              "- 国土地理院 標高タイル / 地理院タイル: 出典を表示して利用",
              "- AWS Terrain Tiles (Mapzen): https://github.com/tilezen/joerd/blob/master/docs/attribution.md",
              "", "Minecraft Bedrock Dedicated Server は同梱していません。初回起動時に、利用者が",
              "Minecraft EULA とプライバシーポリシーに同意したうえで公式サイトからダウンロードします。"]
    return "\n".join(lines) + "\n"


def app_files():
    for item in INCLUDE:
        p = ROOT / item
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not (EXCLUDE_PARTS & set(f.parts)) and f.suffix not in (".pyc", ".tmp"):
                    yield f, f.relative_to(ROOT).as_posix()
        elif p.exists():
            yield p, item


def main():
    ver = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    DIST.mkdir(exist_ok=True)
    gobin = go()
    note = notices()
    for os_, arch, triple, ext in TARGETS:
        exe = "RegionMap.exe" if os_ == "windows" else "start-regionmap"
        out_bin = DIST / "bin" / (f"regionmap-{os_}-{arch}" + (".exe" if os_ == "windows" else ""))
        env = dict(os.environ, CGO_ENABLED="0", GOOS=os_, GOARCH=arch)
        subprocess.run([gobin, "build", "-trimpath", "-ldflags", f"-s -w -X main.version={ver}", "-o", str(out_bin), "."],
                       cwd=ROOT / "launcher", env=env, check=True)
        uv = uv_binary(triple, ext)
        top = f"RegionMap-{ver}"
        entries = [(f"{top}/{exe}", out_bin.read_bytes(), 0o755)]
        entries += [(f"{top}/bin/{n}", b, 0o755) for n, b in uv.items()]
        entries += [(f"{top}/{rel}", f.read_bytes(), 0o644) for f, rel in app_files()]
        entries.append((f"{top}/THIRD_PARTY_NOTICES.txt", note.encode("utf-8"), 0o644))
        name = DIST / f"RegionMap-{ver}-{os_}-{arch}.{ext}"
        if ext == "zip":
            with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
                for arc, data, mode in entries:
                    zi = zipfile.ZipInfo(arc, date_time=(2026, 1, 1, 0, 0, 0))
                    zi.external_attr = (0o100000 | mode) << 16
                    zi.compress_type = zipfile.ZIP_DEFLATED
                    z.writestr(zi, data)
        else:
            with tarfile.open(name, "w:gz") as t:
                for arc, data, mode in entries:
                    ti = tarfile.TarInfo(arc)
                    ti.size, ti.mode, ti.mtime = len(data), mode, 1767225600
                    t.addfile(ti, io.BytesIO(data))
        print(f"{name.name}: {name.stat().st_size / 1e6:.1f} MB, {len(entries)} files")


if __name__ == "__main__":
    main()
