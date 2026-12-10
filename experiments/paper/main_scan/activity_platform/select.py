"""Declare the exact two-slice cohort in freshly generated main-scan run roots."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common.io.atomic import atomic_path
from common.io.json import atomic_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, source_hashes
from common.settings import REPOSITORY_ROOT

from . import design


def write_selection(run_roots, output):
    """Write all planned identities; missing raw records subsequently fail collection.

    Each root contains native ``s_grad_*`` directories. This operation declares
    source locations without reading or changing simulation payloads.
    """
    output = Path(output).resolve()
    if not run_roots or len({name for name, _ in run_roots}) != len(run_roots):
        raise ValueError("supply distinct dataset names and run roots")
    for destination in (output, output.with_suffix(".sources.json")):
        reject_output_overlap(destination, [root for _, root in run_roots])
    rows = []
    for dataset, root in run_roots:
        root = Path(root).resolve()
        for task in design.historical_tasks():
            values = design.parse_run_name(task.UniqueName)
            rows.append(
                {
                    "dataset": dataset,
                    **values,
                    "slice": design.declared_slice(values["alpha"], values["q"]),
                    "run_path": portable_path(root / task.UniqueName, base=output.parent),
                }
            )
    table = design.validate_selection(pd.DataFrame(rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output) as temporary:
        table.to_csv(temporary, index=False)
    atomic_json(
        output.with_suffix(".sources.json"),
        {
            "schema": "ehk-activity-selection/v1",
            "path_base": "manifest-directory",
            "profile": "activity_platform",
            "selected": len(table),
            "selection": portable_path(output, base=output.parent),
            "selection_sha256": sha(output),
            "raw_roots": {name: portable_path(root, base=output.parent) for name, root in run_roots},
            "source_sha256": source_hashes([__file__, design.__file__], root=REPOSITORY_ROOT),
        },
    )
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", required=True, metavar="DATASET=PATH")
    parser.add_argument("--output", type=Path, required=True, help="External selection CSV")
    args = parser.parse_args(argv)
    roots = []
    for item in args.run_root:
        name, separator, value = item.partition("=")
        if not separator or not value:
            parser.error("--run-root requires DATASET=PATH")
        roots.append((name, Path(value).expanduser().resolve()))
    table = write_selection(roots, args.output)
    print(f"{len(table)} planned runs")
    return table


if __name__ == "__main__":
    main()
