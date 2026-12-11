"""Generate a region from a project file.

Preview only:
    .venv/bin/python build_region.py projects/fujisawa.json --area -512 -512 512 512
Write into a world (the server must not be using it):
    .venv/bin/python build_region.py projects/fujisawa.json --world server/worlds/Fujisawa
"""

import argparse
import time
from pathlib import Path

from regionmap import pipeline
from regionmap.project import Project


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", help="project JSON")
    ap.add_argument("--world", help="Bedrock world folder to write into")
    ap.add_argument("--area", type=int, nargs=4, metavar=("X0", "Z0", "X1", "Z1"), help="block area (default: all)")
    ap.add_argument("--job", help="job directory (resume by reusing it)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    project = Project.load(args.project)
    job = Path(args.job or f"jobs/cli-{time.strftime('%Y%m%d-%H%M%S')}")
    reg = project.region
    print(f"region {reg.size_blocks[0]}x{reg.size_blocks[1]} blocks, job {job}", flush=True)

    def progress(n, total, eta, tile=None):
        if n % 8 == 0 or n == total:
            print(f"  {n}/{total} tiles" + (f", ~{eta:.0f}s left" if eta else ""), flush=True)

    res = pipeline.run(project, job, world_path=args.world, area=args.area, workers=args.workers,
                       preview=not args.no_preview, progress=progress, log=lambda m: print(m, flush=True))
    print(res)


if __name__ == "__main__":
    main()
