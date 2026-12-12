import pytest
from fastapi import HTTPException

from regionmap.app.server import safe_name


@pytest.mark.parametrize("name", [
    "World_01",
    "藤沢ワールド",
    "かな カナ",
    "name-with-hyphen",
])
def test_safe_name_accepts_supported_characters(name):
    assert safe_name(name) == name


@pytest.mark.parametrize("name", [
    "",
    ".",
    "..",
    "name/with/slash",
    "name\\\\with\\\\backslash",
    "name!",
    "a" * 49,
])
def test_safe_name_rejects_unsupported_names(name):
    with pytest.raises(HTTPException) as exc:
        safe_name(name)
    assert exc.value.status_code == 400


def test_safe_name_accepts_48_characters():
    name = "a" * 48
    assert safe_name(name) == name
