"""Regression: generated tiles must not change unintentionally.

Needs the cached elevation tiles and OSM data of the Fujisawa project; skipped otherwise.
Update the expected hashes deliberately when the generator is meant to change.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "projects" / "fujisawa_v0.json"
BASELINE = ROOT / "tests" / "data" / "baseline_v0.json"


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    if not (ROOT / "data" / "osm" / "fujisawa.json").exists() or not (ROOT / "data" / "dem").exists():
        pytest.skip("cached Fujisawa data not available")
    from regionmap import pipeline
    from regionmap.project import Project
    p = Project.load(PROJECT)
    p.params["landcover"]["aerial"] = False  # no network: photos would make the baseline depend on downloads
    p.params.setdefault("pavement", {})["aerial"] = False
    fp = pipeline.prepare(p, tmp_path_factory.mktemp("job"), log=lambda m: None)
    pipeline._init(p.to_dict(), str(fp))
    return pipeline._CTX


def test_tiles_match_baseline(ctx):
    from regionmap import generate
    for key, expect in json.loads(BASELINE.read_text()).items():
        tx, tz = map(int, key.split(","))
        vol, _, _ = generate.build_tile(tx, tz, ctx)
        assert hashlib.sha256(vol.tobytes()).hexdigest() == expect, key


def test_tile_seams_agree(ctx):
    """Two neighbouring tiles generated separately agree on the ground along their border."""
    from regionmap import generate
    a, top_a, _ = generate.build_tile(256, -2304, ctx)
    b, top_b, _ = generate.build_tile(512, -2304, ctx)
    # ground continuity: last column of a vs first column of b differ like interior neighbours do
    edge = np.abs(top_a[-1, :].astype(int) - top_b[0, :].astype(int))
    inner = np.abs(np.diff(top_a.astype(int), axis=0))
    assert np.percentile(edge, 95) <= np.percentile(inner, 99) + 1
