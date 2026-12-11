"""Atomic writes into the shared download caches.

Several worker processes / threads may fetch the same tile at the same time, so every writer
uses its own temporary name and the final rename is atomic; if another writer got there first,
the existing file is kept.
"""

import os
import threading
import time
import uuid
from pathlib import Path


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.part")
    mode = "wb" if isinstance(data, (bytes, bytearray)) else "w"
    try:
        with open(tmp, mode, **({} if mode == "wb" else {"encoding": "utf-8"})) as f:
            f.write(data)
        for attempt in range(10):
            try:
                os.replace(tmp, path)  # atomic; a concurrent writer's identical copy is simply replaced
                break
            except PermissionError:
                # Windows refuses to replace a file another process is replacing or has open
                # (WinError 5). Another writer finished the same tile, so keep its copy.
                if path.exists():
                    break
                if attempt == 9:
                    raise
                time.sleep(0.01 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
