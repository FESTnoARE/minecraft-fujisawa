# Test organization

- `tests/` root: isolated domain, service, and component tests. Keep these independent of
  external services and real Bedrock server processes.
- `tests/integration/`: tests that exercise the FastAPI application through HTTP using
  Starlette's `TestClient`. Shared HTTP fixtures live in this directory's `conftest.py`.
- Mark HTTP-level tests with `pytest.mark.integration`; mark isolated tests with
  `pytest.mark.unit` when an explicit marker improves selection or reporting.

Run the full suite with `uv run pytest -q`. Select HTTP integration tests with
`uv run pytest -m integration`; select explicitly marked unit tests with
`uv run pytest -m unit`.
