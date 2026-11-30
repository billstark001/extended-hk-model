"""Atomic publication of figures in their destination file format."""
from pathlib import Path

from common.io.atomic import atomic_path


def save_figure(fig, path, **kwargs):
    path = Path(path)
    with atomic_path(path) as temporary:
        fig.savefig(temporary, format=path.suffix.lstrip('.'), **kwargs)
