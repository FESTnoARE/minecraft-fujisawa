"""Shared validation helpers for application inputs."""

import re

_NAME_RE = re.compile(r"^[A-Za-z0-9぀-ヿ一-鿿_\- ]{1,48}$")


def safe_name(name):
    """Validate a user-visible project/world name."""
    name = (name or "").strip()
    if not _NAME_RE.match(name) or name in (".", ".."):
        from fastapi import HTTPException

        raise HTTPException(400, "名前に使えるのは英数字・かな・漢字・空白・_-(48文字まで)です")
    return name
