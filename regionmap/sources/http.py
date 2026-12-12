"""Shared bounded and cancellation-aware HTTP response handling."""

import requests


class ResponseTooLarge(ValueError):
    """The server response exceeded the per-source memory budget."""


class RequestCancelled(InterruptedError):
    """A generation job was cancelled while receiving a response."""


def get_response_bytes(request, url, *, max_bytes, cancel=None, timeout=(10, 15), **kwargs):
    """Fetch a bounded response body, checking cancellation between streamed chunks.

    The read timeout bounds how long cancellation can be delayed while the socket is idle.
    Responses are always closed, including status and size failures.
    """
    response = request(url, stream=True, timeout=timeout, **kwargs)
    try:
        status = response.status_code
        if status not in (200, 404, 204):
            return status, b""
        if status != 200:
            return status, b""
        length = response.headers.get("Content-Length")
        if length:
            try:
                if int(length) > max_bytes:
                    raise ResponseTooLarge(f"response exceeds {max_bytes} bytes")
            except ValueError as ex:
                if isinstance(ex, ResponseTooLarge):
                    raise
        body = bytearray()
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if cancel is not None and cancel.is_set():
                raise RequestCancelled("cancelled")
            if not chunk:
                continue
            body.extend(chunk)
            if len(body) > max_bytes:
                raise ResponseTooLarge(f"response exceeds {max_bytes} bytes")
        if cancel is not None and cancel.is_set():
            raise RequestCancelled("cancelled")
        return status, bytes(body)
    finally:
        response.close()
