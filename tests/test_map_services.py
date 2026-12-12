import pytest

from regionmap.app.map_services import Geocoder, build_grid


def test_build_grid_for_landmarks_returns_layout_without_lines():
    landmarks = [
        {"name": "a", "bbox": [38.858, 141.343, 38.870, 141.360]},
        {"name": "b", "bbox": [38.920, 141.120, 38.930, 141.135]},
    ]

    result = build_grid({"mode": "landmarks", "landmarks": landmarks, "gap_m": 300, "scale": 2})

    assert [item["name"] for item in result["layout"]["rects"]] == ["a", "b"]
    assert result["layout"]["links"] == [[0, 1]]
    assert result["lines"] == []


def test_build_grid_rejects_invalid_region():
    with pytest.raises(Exception):
        build_grid({"mode": "landmarks", "landmarks": [], "scale": 2})


def test_geocoder_normalizes_limits_and_caches_results():
    calls = []

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return [{
                "display_name": "Fujisawa",
                "lat": "35.34",
                "lon": "139.49",
                "boundingbox": ["35.3", "35.4", "139.4", "139.5"],
            }]

    def request_get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    geocoder = Geocoder(request_get=request_get, clock=lambda: 10.0, sleeper=lambda _: None)

    result = geocoder.search("  Fujisawa  ")
    assert result == [{
        "name": "Fujisawa",
        "lat": 35.34,
        "lon": 139.49,
        "bbox": [35.3, 35.4, 139.4, 139.5],
    }]
    assert geocoder.search("Fujisawa") == result
    assert len(calls) == 1
    assert calls[0][1]["params"] == {"q": "Fujisawa", "format": "jsonv2", "limit": 6}


def test_geocoder_empty_query_does_not_call_provider():
    geocoder = Geocoder(request_get=lambda *args, **kwargs: pytest.fail("unexpected request"))
    assert geocoder.search("  ") == []


def test_geocoder_provider_error_is_reported():
    class Response:
        status_code = 503

    geocoder = Geocoder(request_get=lambda *args, **kwargs: Response(), sleeper=lambda _: None)
    with pytest.raises(RuntimeError, match="地名検索"):
        geocoder.search("藤沢")
