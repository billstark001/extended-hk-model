"""Measure observed activity plateaus and recommendation-algorithm contrasts.

Reads formal or authenticated legacy per-run NPZ collections. Generated tables
and receipts are written only under --output; no manuscript checkout is used.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from common.io.atomic import atomic_path
from common.io.json import atomic_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from common.plateau import PlateauRule
from common.settings import REPOSITORY_ROOT
from ehk.analysis import activity, activity_platforms
from ehk.analysis.activity_platforms import (
    LEGACY_METRICS,
    METRICS,
    POLICIES,
    bootstrap_contrasts,
    combined_quality,
    common_window,
    estimate,
    long_prefix,
    own_metric_values,
    qualities_within,
    single_run_checks,
    window_arrays,
)

CONFIG = ["slice", "alpha", "q", "p"]
SENSITIVITY_TOLERANCES = (0.1, 0.2, 0.3)
SENSITIVITY_BURNINS = (0, 4, 8)


def read_runs(rows):
    """Read authenticated caches into [R,V] matrices using recorded node counts."""
    data = []
    for row in rows.to_dict("records"):
        path = Path(row["cache_path"])
        if sha(path) != row["cache_sha256"]:
            raise ValueError(f"cache hash changed: {path}")
        completed, v, meta = activity.load_run(path)
        for key in CONFIG + ["dataset", "name", "policy", "observed_len"]:
            if meta[key] != row[key]:
                raise ValueError(f"cache identity mismatch for {key}")
        row["nodes"] = int(meta["nodes"])
        if sha(path) != row["cache_sha256"]:
            raise ValueError(f"cache changed during read: {path}")
        data.append((row, np.column_stack((completed.astype(float) / row["nodes"], v))))
    return data


def _write_csv(path, rows):
    with atomic_path(path) as temporary:
        pd.DataFrame(rows).to_csv(temporary, index=False)


def analyze_collection(
    collection,
    output,
    *,
    tolerances=SENSITIVITY_TOLERANCES,
    burnins=SENSITIVITY_BURNINS,
    rule=PlateauRule(),
    bootstrap=2000,
    seed=20261210,
    legacy_coefficients=False,
    single_runs=True,
    overwrite=False,
):
    """Write duration, activity and ratio tables for every selected parameter cell.

    An absent/short common window remains an explicit unresolved row. Means
    retain zero values and equal run weights. Legacy h/m columns are optional
    rescalings and supply no additional time-series observations.
    """
    collection, output = resolve_path(collection, base=Path.cwd()), Path(output).resolve()
    if bootstrap < 1 or not tolerances or not burnins or len(set(tolerances)) != len(tolerances):
        raise ValueError("positive bootstrap and distinct nonempty tolerance settings required")
    if any(not np.isfinite(t) or not 0 < t < 1 for t in tolerances):
        raise ValueError("tolerances must lie between zero and one")
    if any(type(b) is not int or b < 0 for b in burnins) or len(set(burnins)) != len(burnins):
        raise ValueError("distinct nonnegative burnins required")
    manifest_path, collection_path = collection / "manifest.csv", collection / "collection_complete.json"
    protected = [manifest_path, collection_path, collection / "selection.csv"]
    manifest_sha, collection_sha = sha(manifest_path), sha(collection_path)
    manifest = activity.read_manifest(collection)
    if manifest.empty or manifest.duplicated(["dataset", "name"]).any():
        raise ValueError("a nonempty collection of distinct run identities is required")
    protected.extend(Path(p) for p in manifest.cache_path)
    reject_output_overlap(output, protected)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise ValueError("output is nonempty; choose a new directory or explicitly pass --overwrite")
    sources = [
        Path(__file__),
        Path(activity_platforms.__file__),
        Path(activity.__file__),
        REPOSITORY_ROOT / "src/common/plateau.py",
        REPOSITORY_ROOT / "src/common/statistics.py",
    ]
    executing_sources = source_hashes(sources, root=REPOSITORY_ROOT)
    metrics = METRICS + LEGACY_METRICS if legacy_coefficients else METRICS
    windows, coefficients, contrasts, run_diagnostics, curve_rows = [], [], [], [], []
    policy_joint, policy_coefficients, metric_coefficients = [], [], []
    rng = np.random.default_rng(seed)
    primary_tolerance = 0.2 if 0.2 in tolerances else tolerances[0]
    single_burnins = tuple(b for b in burnins if b in (0, 8)) or (burnins[0],)
    completed_configs = 0
    for config, cell in manifest.groupby(CONFIG, sort=True):
        if set(cell.policy) != set(POLICIES):
            raise ValueError(f"both algorithms required in parameter cell {config}")
        header = dict(zip(CONFIG, config))
        runs = {policy: read_runs(cell[cell.policy == policy]) for policy in POLICIES}
        if single_runs:
            for own in runs.values():
                for identity, values in own:
                    identity = {k: identity[k] for k in CONFIG + ["policy", "dataset", "name", "nodes"]}
                    run_diagnostics.extend(
                        single_run_checks(
                            identity, values, burnins=single_burnins, rule=rule, tolerance=primary_tolerance
                        )
                    )
        for burnin in burnins:
            for tolerance in tolerances:
                window, descriptors = common_window(runs[POLICIES[0]], runs[POLICIES[1]], burnin, tolerance, rule=rule)
                window = header | window
                windows.append(window)
                for policy, own in descriptors.items():
                    for metric, info in own.items():
                        curve_rows.append(header | {"policy": policy, "metric": metric} | info)
                        values = own_metric_values(
                            runs[policy],
                            metric,
                            info,
                            header["alpha"],
                            header["q"],
                            minimum_span=rule.minimum_span,
                            legacy_coefficients=legacy_coefficients,
                        )
                        metric_coefficients.append(
                            header
                            | {
                                "policy": policy,
                                "burnin": burnin,
                                "tolerance": tolerance,
                                "activity_metric": metric,
                                "metric": ("h_inferred" if metric == "R" else "m_inferred")
                                if legacy_coefficients
                                else metric,
                                "start": info["plateau_start"],
                                "stop": info["plateau_stop"],
                                "span": info["observed_stable_span"],
                                "status": info["status"],
                                "right_censored": info["right_censored"],
                                "selected": len(runs[policy]),
                                "estimate_available": values is not None,
                                "clean_band": info["clean_band"],
                                "quality": info["quality"],
                                "weak_irregular": info["weak_irregular"],
                                "outside_fraction": info["outside_fraction"],
                                "outside_blocks": info["isolated_outside_blocks"],
                                "maximum_block_relative_deviation": info["maximum_block_relative_deviation"],
                            }
                            | estimate(values if values is not None else [])
                        )
                    infos = list(own.values())
                    valid = all(long_prefix(v, rule.minimum_span) for v in infos)
                    stop = min(v["plateau_stop"] for v in infos) if valid else None
                    quality = (
                        combined_quality(qualities_within(runs[policy], burnin, stop, tolerance, rule=rule).values())
                        if valid
                        else {}
                    )
                    status = (
                        (
                            "weak_irregular_joint_prefix"
                            if quality.get("weak_irregular")
                            else "observed_joint_quasi_plateau"
                        )
                        if valid
                        else "short_or_unresolved"
                    )
                    censored = any(v["right_censored"] for v in infos if v["plateau_stop"] == stop) if valid else None
                    own_base = (
                        header
                        | quality
                        | {
                            "policy": policy,
                            "burnin": burnin,
                            "tolerance": tolerance,
                            "start": burnin,
                            "stop": stop,
                            "span": stop - burnin if valid else None,
                            "status": status,
                            "right_censored": censored,
                        }
                    )
                    policy_joint.append(
                        own_base
                        | {
                            "R_status": own["R"]["status"],
                            "V_status": own["V"]["status"],
                            "full_cohort_stop": min(v["full_cohort_stop"] for v in infos),
                            "selected": len(runs[policy]),
                        }
                    )
                    if valid:
                        own_array = window_arrays(
                            runs[policy],
                            burnin,
                            stop,
                            header["alpha"],
                            header["q"],
                            legacy_coefficients=legacy_coefficients,
                        )
                        policy_coefficients.extend(
                            own_base | {"metric": metric} | estimate(own_array[:, i])
                            for i, metric in enumerate(metrics)
                        )
                if window["stop"] is None:
                    continue
                arrays = {
                    policy: window_arrays(
                        own,
                        window["start"],
                        window["stop"],
                        header["alpha"],
                        header["q"],
                        legacy_coefficients=legacy_coefficients,
                    )
                    for policy, own in runs.items()
                }
                base = {
                    k: window[k]
                    for k in CONFIG
                    + [
                        "burnin",
                        "tolerance",
                        "start",
                        "stop",
                        "span",
                        "right_censored",
                        "status",
                        "window_quality",
                        "clean_band",
                        "weak_irregular",
                        "outside_fraction_max",
                        "outside_blocks_total",
                        "maximum_block_relative_deviation",
                    ]
                }
                for policy, values in arrays.items():
                    coefficients.extend(
                        base | {"policy": policy, "metric": metric} | estimate(values[:, i])
                        for i, metric in enumerate(metrics)
                    )
                contrasts.extend(
                    base | row | {"n_structure": len(arrays[POLICIES[0]]), "n_opinion": len(arrays[POLICIES[1]])}
                    for row in bootstrap_contrasts(
                        arrays[POLICIES[0]],
                        arrays[POLICIES[1]],
                        rng,
                        bootstrap,
                        legacy_coefficients=legacy_coefficients,
                    )
                )
        completed_configs += 1
        if completed_configs % 8 == 0:
            print(f"{completed_configs} parameter/p cells diagnosed", flush=True)
    reference = pd.DataFrame(windows)
    reference = reference[reference.tolerance == primary_tolerance].copy()
    mergekeys = CONFIG + ["burnin", "tolerance"]
    if coefficients:
        table = pd.DataFrame(coefficients)
        for policy in POLICIES:
            for metric in metrics:
                subset = table[(table.policy == policy) & (table.metric == metric)]
                subset = subset[mergekeys + ["n", "mean", "low", "high"]].rename(
                    columns={k: f"{policy}_{metric}_{k}" for k in ("n", "mean", "low", "high")}
                )
                reference = reference.merge(subset, how="left", on=mergekeys, validate="one_to_one")
    if contrasts:
        table = pd.DataFrame(contrasts)
        subset = table[table.metric == "F_mean_R_over_mean_V"]
        subset = subset[mergekeys + ["ratio_O_over_S", "low", "high"]].rename(
            columns={"ratio_O_over_S": "F", "low": "F_low", "high": "F_high"}
        )
        reference = reference.merge(subset, how="left", on=mergekeys, validate="one_to_one")
    # Keep machine-readable output columns when every common window is unresolved.
    for name in ("F", "F_low", "F_high"):
        if name not in reference:
            reference[name] = np.nan
    estimate_columns = CONFIG + [
        "burnin",
        "tolerance",
        "start",
        "stop",
        "span",
        "status",
        "right_censored",
        "policy",
        "metric",
        "n",
        "mean",
        "sd",
        "low",
        "high",
    ]
    contrast_columns = CONFIG + [
        "burnin",
        "tolerance",
        "start",
        "stop",
        "span",
        "status",
        "right_censored",
        "metric",
        "ratio_O_over_S",
        "bootstrap_valid",
        "bootstrap_repetitions",
        "low",
        "high",
        "n_structure",
        "n_opinion",
    ]
    outputs = {
        "common_platform_windows.csv": windows,
        "platform_coefficients.csv": coefficients if coefficients else pd.DataFrame(columns=estimate_columns),
        "platform_algorithm_contrasts.csv": contrasts if contrasts else pd.DataFrame(columns=contrast_columns),
        "mean_platform_diagnostics.csv": curve_rows,
        "mean_plateau_reference.csv": [
            row for row in curve_rows if row["burnin"] == burnins[0] and row["tolerance"] == primary_tolerance
        ],
        "policy_joint_platforms.csv": policy_joint,
        "policy_platform_coefficients.csv": (
            policy_coefficients if policy_coefficients else pd.DataFrame(columns=estimate_columns)
        ),
        "metric_platform_coefficients.csv": metric_coefficients,
        "reference_platform_coefficients.csv": reference.to_dict("records"),
    }
    if 0 in burnins and 0.2 in tolerances:
        outputs["mean_plateau_reference20.csv"] = [
            row for row in curve_rows if row["burnin"] == 0 and row["tolerance"] == 0.2
        ]
    if run_diagnostics:
        outputs["single_run_platforms.csv"] = run_diagnostics
        outputs["single_run_platform_summary.csv"] = (
            pd.DataFrame(run_diagnostics)
            .groupby(CONFIG + ["policy", "metric", "burnin", "event_target", "status"], dropna=False)
            .size()
            .rename("count")
            .reset_index()
            .to_dict("records")
        )
    # Authenticate immutable inputs again before publishing new derived products.
    if sha(manifest_path) != manifest_sha or sha(collection_path) != collection_sha:
        raise ValueError("collection identity changed during analysis")
    for row in manifest.itertuples(index=False):
        if sha(row.cache_path) != row.cache_sha256:
            raise ValueError("activity cache changed during analysis")
    if source_hashes(sources, root=REPOSITORY_ROOT) != executing_sources:
        raise ValueError("analysis source changed during execution")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        _write_csv(output / name, rows)
    receipt = {
        "schema": "ehk-activity-platform-analysis-v3",
        "path_base": "manifest-directory",
        "source_manifest": portable_path(manifest_path, base=output),
        "manifest_sha256": manifest_sha,
        "source_collection": portable_path(collection_path, base=output),
        "collection_complete_sha256": collection_sha,
        "source_sha256": executing_sources,
        "runs": len(manifest),
        "parameter_p_cells": completed_configs,
        "partial": False,
        "metrics": metrics,
        "legacy_coefficients": legacy_coefficients,
        "tolerances": tolerances,
        "burnins": burnins,
        "rule": asdict(rule),
        "bootstrap": bootstrap,
        "seed": seed,
        "single_runs": single_runs,
        "single_run_burnins": single_burnins,
        "single_run_tolerance": primary_tolerance,
        "single_run_event_targets": [100, 200],
        "windows": "intersection of R,V for both algorithms; full initial cohort only",
        "uncertainty": "independent within-algorithm run bootstrap, retaining joint R,V; conditional on selected W",
        "coefficient_mean_intervals": "95% Student t intervals between runs, conditional on selected W",
        "censored": "no confirmed departure before full-cohort support or observation ends",
        "window_quality": "recomputed within W; isolated excursions flagged; irregular fraction from rule",
        "primary_tolerance": primary_tolerance,
        "output_sha256": {name: sha(output / name) for name in outputs},
    }
    atomic_json(output / "platform_coefficients_receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--tolerances", type=float, nargs="+", default=SENSITIVITY_TOLERANCES)
    parser.add_argument("--burnins", type=int, nargs="+", default=SENSITIVITY_BURNINS)
    parser.add_argument("--block-width", type=int, default=8)
    parser.add_argument("--persistence", type=int, default=2)
    parser.add_argument("--minimum-span", type=int, default=16)
    parser.add_argument("--irregular-fraction", type=float, default=0.25)
    parser.add_argument("--legacy-coefficients", action="store_true", help="also export historical R/q and V/alpha")
    parser.add_argument("--skip-single-runs", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace derived products under --output")
    args = parser.parse_args(argv)
    receipt = analyze_collection(
        args.input,
        args.output,
        tolerances=tuple(args.tolerances),
        burnins=tuple(args.burnins),
        rule=PlateauRule(args.block_width, args.persistence, args.minimum_span, args.irregular_fraction),
        bootstrap=args.bootstrap,
        seed=args.seed,
        legacy_coefficients=args.legacy_coefficients,
        single_runs=not args.skip_single_runs,
        overwrite=args.overwrite,
    )
    print(f"{receipt['runs']} runs; {receipt['parameter_p_cells']} parameter/p cells", flush=True)


if __name__ == "__main__":
    main()
