"""Re-run a job's project as a preview into another folder (nothing is written to worlds).

  python tools/preview_job.py data/jobs/<job> OUT_DIR [--set region.warp=2d ...]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regionmap import pipeline  # noqa: E402
from regionmap.project import Project  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    ap.add_argument("--set", action="append", default=[], help="dotted.key=json value")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    d = json.loads((Path(a.job) / "project.json").read_text(encoding="utf-8"))
    for kv in a.set:
        k, v = kv.split("=", 1)
        node = d
        ks = k.split(".")
        for p in ks[:-1]:
            node = node.setdefault(p, {})
        node[ks[-1]] = json.loads(v)
    r = pipeline.run(Project.from_dict(d), a.out, workers=a.workers,
                     log=lambda m: None if m.startswith(("OSM の取得", "国土地理院", "tiles")) else print(m, flush=True))
    print("done", r["seconds"], "s", r["tiles"], "tiles ->", Path(a.out) / "preview.png")


if __name__ == "__main__":
    main()
