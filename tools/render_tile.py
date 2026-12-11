"""Render generated tiles of a job at full resolution (1 pixel = 1 block, top block colours).

  python tools/render_tile.py data/jobs/<job> TX TZ [TX TZ ...] -o out.png [--scale 3]

Uses the job's project.json and features.pkl; nothing is written to the world.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regionmap import generate, osm, pipeline  # noqa: E402
from regionmap.blocks import COLORS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("coords", nargs="+", type=int)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--scale", type=int, default=2)
    a = ap.parse_args()
    job = Path(a.job)
    pipeline._init(json.loads((job / "project.json").read_text(encoding="utf-8")), str(job / "features.pkl"))
    ctx = pipeline._CTX
    f = ctx.index.f
    if not getattr(f, "water_level", None):  # features made before lake levels existed
        osm._water_levels(f, ctx.ground_at)
    lut = np.array(COLORS, dtype=np.uint8)
    imgs = []
    for tx, tz in zip(a.coords[::2], a.coords[1::2]):
        _, top, tb = generate.build_tile(tx, tz, ctx)
        imgs.append(lut[tb].transpose(1, 0, 2))
        np.save(Path(a.out).with_suffix(f".{tx}_{tz}.npy"), np.stack([top, tb]))
    gap = np.full((imgs[0].shape[0], 6, 3), 255, np.uint8)
    row = np.concatenate(sum([[im, gap] for im in imgs], [])[:-1], axis=1)
    Image.fromarray(row).resize((row.shape[1] * a.scale, row.shape[0] * a.scale), Image.NEAREST).save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
