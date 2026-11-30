"""Write heterogeneous rows without dropping fields."""

import csv
import json
import math

from common.io.atomic import atomic_path


def _csv_value(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, allow_nan=False, separators=(',', ':'))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('CSV nonfinite numeric values must be explicit missing values, not NaN/Inf')
    return value


def write_csv(path, rows, fields=None):
    """Atomically export rows, encoding structured cells as strict JSON."""
    if fields is None:
        rows = list(rows)
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ['dataset', 'run_id', 'status']
    with atomic_path(path) as temporary:
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='raise')
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _csv_value(value) for key, value in row.items()})


def table(path, rows):
    """Write CSV rows using the sorted union of their keys, creating parents; missing fields are blank."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def numeric_rows(path):
    """Read CSV rows, parsing numeric cells and representing empty cells as NaN."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value) if value != "" else math.nan
            except (ValueError, TypeError):
                pass
    return rows
