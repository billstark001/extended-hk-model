"""Read portable figure inputs without a manuscript checkout."""

import gzip
import json
from pathlib import Path


def read_plot_data(directory):
    """Accept editable JSON or the identical frozen JSON stored with gzip."""
    directory = Path(directory)
    path = directory / "plot_data.json"
    if path.is_file():
        return path, json.loads(path.read_text(encoding="utf-8"))
    path = directory / "plot_data.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return path, json.load(stream)
