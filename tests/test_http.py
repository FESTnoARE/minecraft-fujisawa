import threading

import pytest
import requests

from regionmap.sources.http import RequestCancelled, ResponseTooLarge, get_response_bytes


class Response:
    def __init__(self, chunks, status=200, headers=None):
        self.chunks = chunks
        self.status_code = status
        self.headers = headers or {}
        self.closed = False

    def iter_content(self, chunk_size=65536):
        yield from self.chunks

    def close(self):
        self.closed = True


def test_response_body_is_bounded_and_closed():
    response = Response([b"1234", b"5678"])
    with pytest.raises(ResponseTooLarge):
        get_response_bytes(lambda *a, **k: response, "https://example.test", max_bytes=6)
    assert response.closed


def test_content_length_rejected_before_streaming():
    response = Response([b"ignored"], headers={"Content-Length": "100"})
    with pytest.raises(ResponseTooLarge):
        get_response_bytes(lambda *a, **k: response, "https://example.test", max_bytes=10)
    assert response.closed


def test_cancellation_during_stream_closes_response():
    cancel = threading.Event()
    response = Response([b"first", b"second"])
    def chunks(chunk_size=65536):
        yield b"first"
        cancel.set()
        yield b"second"
    response.iter_content = chunks
    with pytest.raises(RequestCancelled):
        get_response_bytes(lambda *a, **k: response, "https://example.test",
                           max_bytes=100, cancel=cancel)
    assert response.closed


def test_non_success_status_does_not_read_body():
    response = Response([b"not-read"], status=429)
    status, body = get_response_bytes(lambda *a, **k: response, "https://example.test",
                                      max_bytes=10)
    assert (status, body) == (429, b"")
    assert response.closed


def test_request_uses_bounded_connect_and_read_timeout():
    seen = {}
    response = Response([b"ok"])
    def request(url, **kwargs):
        seen.update(kwargs)
        return response
    assert get_response_bytes(request, "https://example.test", max_bytes=10)[1] == b"ok"
    assert seen["timeout"] == (10, 15)
    assert seen["stream"] is True
