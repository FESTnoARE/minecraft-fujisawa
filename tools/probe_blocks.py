"""Check that BDS accepts palette blocks (name and states): writes a small world with each block
on a row, loads it in a throw-away BDS copy and runs testforblock with the expected states.

  python tools/probe_blocks.py [name-prefix ...]     (default: every palette entry after index 45)
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regionmap.bds import verify  # noqa: E402
from regionmap.bedrock import world  # noqa: E402
from regionmap.blocks import AIR, ID, NAMES  # noqa: E402
from regionmap.region import MIN_Y  # noqa: E402
from regionmap.writer import Stager, commit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def state_text(name):
    st = world.STATES.get(name, {})
    parts = []
    for k, v in st.items():
        if isinstance(v, str):
            parts.append(f'"{k}"="{v}"')
        elif type(v).__name__ == "Byte":
            parts.append(f'"{k}"={"true" if v.v else "false"}')
        else:
            parts.append(f'"{k}"={int(v.v)}')
    base = name.split("|", 1)[0]
    return base + (" [" + ",".join(parts) + "]" if parts else "")


def main():
    pref = sys.argv[1:]
    names = [n for n in NAMES[46:] if not pref or any(n.startswith(p) for p in pref)]
    H = 384
    vol = np.full((256, H, 256), AIR, dtype=np.uint16)
    vol[:, 0, :] = ID["bedrock"]
    vol[:, 1:60, :] = ID["stone"]
    y = 60
    exp = []
    for k, n in enumerate(names):
        x, z = k % 16, k // 16  # all inside chunk (0, 0): one ticking area loads them
        vol[x, y, z] = ID[n]
        exp.append((x, y + MIN_Y, z, state_text(n)))
    tmp = Path(tempfile.mkdtemp(dir=ROOT / "data", prefix="probe_"))
    try:
        st = Stager(tmp / "stage")
        st.stage(0, 0, vol)
        commit(tmp / "world", st, spawn=(8, y + MIN_Y + 2, 8), level_name="probe")
        res = verify.run(tmp / "world", ROOT / "server", exp=exp, port=19310, log=print)
        found = [l for l in res.get("lines", []) if "Successfully found" in l]
        bad = []
        for (x, yy, z, txt) in exp:
            if not any(f"{x}, {yy}, {z}" in l or f"{x},{yy},{z}" in l for l in found):
                bad.append(txt)
        print(f"accepted {len(exp) - len(bad)}/{len(exp)}")
        for b in bad:
            print("  NOT ACCEPTED:", b)
        if res.get("errors"):
            print("errors:", res["errors"][:5])
        if len(found) != len(exp):
            print("\n".join(l for l in res.get("lines", []) if "testforblock" in l.lower() or "block" in l.lower())[:3000])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
