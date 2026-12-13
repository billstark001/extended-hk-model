"""Write heterogeneous rows without dropping fields."""

import csv
import gzip
import io
import json
import math
from contextlib import contextmanager
from pathlib import Path

from common.io.atomic import atomic_path

CSV_FIELD_LIMIT = 64 << 20


def csv_dict_reader(stream):
    """Read scientific JSON cells up to 64 MiB, preserving larger caller limits.

    Python's default 128 KiB cap is smaller than a B321 moving ledger. The
    parser limit is process-wide, so raise it monotonically instead of restoring
    a smaller value while another reader may still be consuming its stream.
    """
    csv.field_size_limit(max(csv.field_size_limit(), CSV_FIELD_LIMIT))
    return csv.DictReader(stream)


@contextmanager
def csv_stream(path, mode):
    """Read historical CSV or explicitly export deterministic gzip CSV."""
    if str(path).endswith('.gz'):
        with gzip.GzipFile(filename=str(path), mode=mode[0] + 'b', compresslevel=3, mtime=0) as binary:
            with io.TextIOWrapper(binary, encoding='utf-8', newline='') as handle:
                yield handle
    else:
        with open(path, mode, encoding='utf-8', newline='') as handle:
            yield handle


def csv_rows(path):
    """Stream historical or explicitly exported scientific CSV rows."""
    with csv_stream(path, 'rt') as handle:
        yield from csv_dict_reader(handle)


def parse_csv_scalar(value):
    """Decode established scientific CSV cells without rounding integer IDs."""
    if value == '':
        return None
    if value in ('True', 'False'):
        return value == 'True'
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def write_rows(path, keys, rows):
    """Explicit CSV export preserving the established scalar cell contract.

    Unlike write_csv's structured derived-table protocol, this writes ordinary
    row sequences, retaining float round trips and blank missing cells.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with csv_stream(path, 'wt') as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        writer.writerows(rows)


def write_dict_rows(path, rows, *, fields=None):
    """Export scientific row mappings through the shared round-trip CSV writer."""
    if fields is None:
        rows = list(rows)
        fields = list(dict.fromkeys(key for row in rows for key in row))
    fields = list(fields)
    write_rows(path, fields, ([row.get(key, "") for key in fields] for row in rows))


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
        rows = list(csv_dict_reader(stream))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value) if value != "" else math.nan
            except (ValueError, TypeError):
                pass
    return rows
