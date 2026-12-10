"""Rebuild activity means and support tables from authenticated per-run caches."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.io.references import resolve_path
from ehk.analysis.activity import aggregate_collection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Completed collection directory or catalog reference")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-coefficients", action="store_true", help="Also export R/q and V/alpha rescalings")
    args = parser.parse_args(argv)
    collection = resolve_path(args.input, base=Path.cwd())
    return aggregate_collection(collection, args.output, include_rescaled=args.legacy_coefficients)


if __name__ == "__main__":
    main()
