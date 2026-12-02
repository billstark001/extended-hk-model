"""Link macOS executables on local storage while retaining original receipts."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
import tempfile

from common.io.atomic import atomic_path
from common.io.json import sha
from common.runtime.locks import file_lock


def _publish(source: Path, target: Path, expected: str) -> None:
    with atomic_path(target) as temporary:
        shutil.copy2(source, temporary)
        if sha(temporary) != expected:
            raise RuntimeError('Native executable copy differs')
    if sha(target) != expected:
        raise RuntimeError('Published native executable differs')


@contextmanager
def build_executable(target, environment):
    """Yield a compiler output and environment; publish verified Darwin builds.

    macOS exFAT linking can leave zero executable headers. Both the linker
    output and its temporary files therefore stay on local APFS until copied.
    Other platforms retain the caller's output and environment unchanged.
    """
    target = Path(target)
    if sys.platform != 'darwin':
        yield target, environment
        return
    with tempfile.TemporaryDirectory(prefix='ehk-native-link-', dir='/private/tmp') as directory:
        stage = Path(directory)
        temporary = stage / 'tmp'
        temporary.mkdir()
        compiled = stage / target.name
        yield compiled, {**environment, 'TMPDIR': str(temporary), 'GOTMPDIR': str(temporary)}
        _publish(compiled, target, sha(compiled))


def executable_path(binary, *, cache_root=None) -> Path:
    """Return a verified local Darwin copy without changing the saved binding."""
    binary = Path(binary)
    if sys.platform != 'darwin':
        return binary
    digest = sha(binary)
    root = (Path(cache_root) if cache_root is not None
            else Path.home() / 'Library/Caches/extended-hk-model/native')
    root.mkdir(parents=True, exist_ok=True)
    target = root / digest / binary.name
    with file_lock(root / (digest + '.lock'), timeout=180.):
        if not target.is_file() or sha(target) != digest:
            _publish(binary, target, digest)
    return target
