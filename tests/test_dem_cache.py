from collections import OrderedDict

import numpy as np

from regionmap.sources import dem


def test_decoded_tile_cache_is_lru_and_bounded_by_bytes_and_count(monkeypatch):
    monkeypatch.setattr(dem, "_tiles", OrderedDict())
    monkeypatch.setattr(dem, "_cache_bytes", 0)
    monkeypatch.setattr(dem, "DEM_CACHE_MAX_BYTES", 32)
    monkeypatch.setattr(dem, "DEM_CACHE_MAX_TILES", 2)

    a = np.zeros(4, dtype=np.float32)
    b = np.ones(4, dtype=np.float32)
    c = np.full(4, 2, dtype=np.float32)
    d = np.full(4, 3, dtype=np.float32)

    dem._cache_put("a", a)
    dem._cache_put("b", b)
    dem._cache_put("c", c)

    assert len(dem._tiles) == 2
    assert dem._cache_bytes == 32
    assert dem._cache_get("a") == (None, False)
    assert dem._cache_get("b")[1] is True

    dem._cache_put("d", d)
    assert list(dem._tiles) == ["b", "d"]
    assert dem._cache_bytes <= dem.DEM_CACHE_MAX_BYTES


def test_decoded_tile_larger_than_budget_is_not_cached(monkeypatch):
    monkeypatch.setattr(dem, "_tiles", OrderedDict())
    monkeypatch.setattr(dem, "_cache_bytes", 0)
    monkeypatch.setattr(dem, "DEM_CACHE_MAX_BYTES", 8)
    monkeypatch.setattr(dem, "DEM_CACHE_MAX_TILES", 2)

    dem._cache_put("large", np.zeros(4, dtype=np.float32))

    assert not dem._tiles
    assert dem._cache_bytes == 0
