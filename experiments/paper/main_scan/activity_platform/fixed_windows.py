"""Compare realized activity on five fixed intervals of the first 128 updates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ehk.analysis.activity_platforms import (
    LEGACY_METRICS,
    METRICS,
    POLICIES,
    bootstrap_contrasts,
    estimate,
    window_arrays,
)
from experiments.paper.main_scan.activity_platform import design
from experiments.paper.main_scan.activity_platform.analysis_io import CONFIG, AnalysisFiles, read_runs

SCHEMA = "ehk-activity-fixed-windows-v1"
FIXED_WINDOWS = ((0, 1), (0, 16), (16, 64), (64, 128), (0, 128))
MAX_UPDATES = max(stop for _, stop in FIXED_WINDOWS)
WINDOW_METRICS = METRICS + LEGACY_METRICS
FACTOR = "ratio_of_mean_R_over_mean_V"


def _window(runs, header):
    """Keep one row per selected run, including missing windows with no estimate."""
    start, stop = header["start"], header["stop"]
    complete = [(row, a) for row, a in runs if len(a) >= stop]
    means = (
        window_arrays(complete, start, stop, header["alpha"], header["q"], legacy_coefficients=True)
        if complete
        else np.empty((0, len(WINDOW_METRICS)))
    )
    values = {
        (row["dataset"], row["name"]): dict(zip(WINDOW_METRICS, mean))
        for (row, _), mean in zip(complete, means, strict=True)
    }
    rows = []
    for row, a in runs:
        observed = min(len(a), MAX_UPDATES)
        key = (row["dataset"], row["name"])
        rows.append(
            header
            | {k: row[k] for k in ("dataset", "name", "history", "replicate", "T", "horizon", "nodes") if k in row}
            | {"observed": observed, "status": "complete" if key in values else "short_record"}
            | values.get(key, dict.fromkeys(WINDOW_METRICS))
        )
    counts = {"selected": len(runs), "short_record": len(runs) - len(complete)}
    cells = [header | counts | {"metric": metric} | estimate(means[:, i]) for i, metric in enumerate(WINDOW_METRICS)]
    return rows, cells, means


def _contrasts(s, o, rng, bootstrap):
    """Use the fixed-window study's column names, including explicit missing contrasts."""
    if min(len(s), len(o)):
        for result in bootstrap_contrasts(s, o, rng, bootstrap, legacy_coefficients=True):
            if result["metric"] == "F_mean_R_over_mean_V":
                result["metric"] = FACTOR
            result["opinion_over_structure"] = result.pop("ratio_O_over_S")
            yield result
    else:
        for metric in (*WINDOW_METRICS, FACTOR):
            yield dict(
                metric=metric,
                opinion_over_structure=None,
                bootstrap_valid=0,
                bootstrap_repetitions=0,
                low=None,
                high=None,
            )


def _summary(runs, contrasts, bootstrap, seed):
    """Describe coverage, normalized first-step activity and the balanced example."""
    coverage = []
    for (start, stop), group in runs.groupby(["start", "stop"]):
        n = int((group.status == "complete").sum())
        coverage.append(dict(start=int(start), stop=int(stop), complete=n, short_record=len(group) - n))

    # Normalize before pooling across different rates. Restart the historical
    # bootstrap stream for each slice independently of the cell comparisons.
    first = runs[runs.stop == 1]
    initial, ratios = [], []
    for section in ("all", "diagonal", "antidiagonal"):
        subset = first if section == "all" else first[first["slice"] == section]
        arrays = {}
        for policy, own in subset.groupby("policy"):
            arrays[policy] = own[list(LEGACY_METRICS)].to_numpy(dtype=float)
            initial.append(dict(slice=section, policy=policy, h=estimate(own.h_inferred), m=estimate(own.m_inferred)))
        if set(arrays) == set(POLICIES):
            s, o = (arrays[policy] for policy in POLICIES)
            labels = ("h_opinion_over_structure", "m_opinion_over_structure", "initial_activity_factor")
            for label, result in zip(
                labels, bootstrap_contrasts(s, o, np.random.default_rng(seed), bootstrap), strict=True
            ):
                ratios.append(
                    dict(
                        slice=section,
                        metric=label,
                        point=result["ratio_O_over_S"],
                        low=result["low"],
                        high=result["high"],
                        bootstrap_valid=result["bootstrap_valid"],
                    )
                )

    balanced = []
    example = runs[(runs.alpha == 0.05) & (runs.q == 0.05)]
    for (p, policy, start, stop), group in example.groupby(["p", "policy", "start", "stop"]):
        good = group[group.status == "complete"]
        balanced.append(
            dict(
                p=float(p),
                policy=policy,
                start=int(start),
                stop=int(stop),
                complete=len(good),
                short_record=len(group) - len(good),
                **{key: float(good[key].mean()) if len(good) else None for key in WINDOW_METRICS},
            )
        )
    return {
        "coverage": {"selected": len(first), "successful": len(first)},
        "windows": coverage,
        "initial": initial,
        "initial_ratios": ratios,
        "balanced_windows": balanced,
        "balanced_contrasts": [row for row in contrasts if row["alpha"] == row["q"] == 0.05],
    }


def analyze_fixed_windows(collection, output, *, bootstrap=2000, seed=20261210, overwrite=False):
    """Use authenticated prefixes from collect/adopt without fitting plateau boundaries."""
    if bootstrap < 1:
        raise ValueError("positive bootstrap repetitions required")
    files = AnalysisFiles(collection, output, sources=[__file__, design.__file__], overwrite=overwrite)
    rng = np.random.default_rng(seed)
    records, cells, contrasts = [], [], []
    # Preserve the original draw order, including [0,128) before [16,64).
    manifest = files.manifest.sort_values(["dataset", "name"])
    for key, cell in manifest.groupby(CONFIG, sort=True):
        section, alpha, q, p = key
        if section != design.declared_slice(alpha, q) or p not in design.PS or not set(cell.policy) <= set(POLICIES):
            raise ValueError(f"outside the activity design: {key}")
        runs = {policy: read_runs(group) for policy, group in cell.groupby("policy")}
        if any(row.get("history", 0) != 0 for group in runs.values() for row, _ in group):
            raise ValueError("fixed windows require k_h=0")
        for start, stop in sorted(FIXED_WINDOWS):
            header = dict(zip(CONFIG, key)) | {"start": start, "stop": stop}
            arrays = {}
            for policy in POLICIES:
                rows, summaries, means = _window(runs.get(policy, []), header | {"policy": policy})
                records.extend(rows)
                cells.extend(summaries)
                arrays[policy] = means
            s, o = (arrays[policy] for policy in POLICIES)
            counts = {"n_structure": len(s), "n_opinion": len(o)}
            contrasts.extend(header | counts | row for row in _contrasts(s, o, rng, bootstrap))

    runs = pd.DataFrame(records).sort_values(["dataset", "name", "start", "stop"])
    outputs = {
        "run_windows.csv": runs,
        "cell_windows.csv": cells,
        "algorithm_contrasts.csv": contrasts,
        "summary.json": _summary(runs, contrasts, bootstrap, seed),
    }
    receipt = {
        "schema": SCHEMA,
        "windows": FIXED_WINDOWS,
        "metrics": WINDOW_METRICS,
        "bootstrap": bootstrap,
        "seed": seed,
        "support": "Each [start,stop) requires observed_len >= stop. Retain zeros without padding.",
        "uncertainty": "95% Student t for run means, independent joint R,V run bootstrap for O/S ratios.",
        "initial_ratios": "Pool first-step R/q and V/alpha by run, then compare algorithms.",
    }
    return files.publish(outputs, "fixed_windows_receipt.json", receipt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Completed activity collection directory or catalog reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--overwrite", action="store_true", help="Replace derived products under --output")
    args = parser.parse_args(argv)
    receipt = analyze_fixed_windows(
        args.input, args.output, bootstrap=args.bootstrap, seed=args.seed, overwrite=args.overwrite
    )
    print(f"{receipt['runs']} runs, {receipt['parameter_p_cells']} parameter/p cells")


if __name__ == "__main__":
    main()
