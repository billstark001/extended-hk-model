"""Publish complete files without exposing a partially written destination."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import time


@contextmanager
def atomic_path(path):
    """Yield a same-directory temporary path; retain the old file on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(handle)
    temporary = Path(temporary)
    try:
        yield temporary
        deadline = time.monotonic() + 1.
        while True:
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if (os.name != 'nt' or getattr(error, 'winerror', None) not in (5, 32, 33)
                        or time.monotonic() >= deadline):
                    raise
                time.sleep(.01)
    finally:
        temporary.unlink(missing_ok=True)
