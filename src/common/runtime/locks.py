"""Process-released file locks shared by workflows and native builds."""
from __future__ import annotations

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import time


@contextmanager
def file_lock(path, *, timeout=0., create=True, busy_message=None):
    """Lock byte zero without writing first; yield the owned binary stream.

    A zero timeout fails immediately. ``create=False`` probes an existing
    native writer lock without creating or modifying it. Lock files persist;
    ownership ends when the handle closes, including after a process crash.
    """
    if timeout < 0:
        raise ValueError('lock timeout must be nonnegative')
    with Path(path).open('a+b' if create else 'r+b') as stream:
        deadline = time.monotonic() + timeout
        while True:
            try:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                message = busy_message or f'File is busy: another writer owns {path}'
                if timeout == 0:
                    raise RuntimeError(message) from error
                if time.monotonic() >= deadline:
                    raise TimeoutError(message) from error
                time.sleep(min(.05, max(0., deadline - time.monotonic())))
        try:
            yield stream
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
