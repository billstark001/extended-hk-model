"""Read-only analysis of the authenticated data1 main-scan statistics.

SQLite is opened with mode=ro&immutable=1 and query_only=1. Only scalar JSON
fields are selected; saved state-index arrays are never decoded. Bootstrap
resampling preserves each observed history/repost stratum's design weight.
Algorithms are resampled independently: historical replicate IDs are not
evidence of shared initial states. No simulation is executed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from common.settings import REPOSITORY_ROOT

EXPECTED_DB_SHA = "fc091b7cb7ff3f022bbe5d3fa51cd33739c42ce757b4f728f2f1f8da354a9236"
ANALYSIS_IDS = {
    "877fd174178964f17d50daa03bb075e82405ae38ed09496013cab5769abe9edd",
    "e32a24899e6bb8f6c098bb1ad4fca71dcb31fde2af34a78fe0e76f390417094f",
}
GRID = np.array([0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0])
POLICIES = ("StructureM9", "OpinionM9")
SCOPES = ("pooled_original_design", "kh0_all_p", "kh0_p0", "kh0_p0.1", "kh0_p0.25", "kh0_p0.5")
DEFINITIONS = (
    ("mean_iw_0.5", "mean", 0.5),
    ("mean_iw_0.6", "mean", 0.6),
    ("mean_iw_0.7", "mean", 0.7),
    ("high_iw0.6_share0.5", "high", 0.5),
)
FIELDS = (
    "name",
    "origin",
    "tolerance",
    "decay",
    "rewiring",
    "repost_rate",
    "recsys_type",
    "post_retain_count",
    "step",
    "pathway_integral",
    "last_opinion_peak_count",
    "endpoint_complement",
    "metric_revision",
    "complete",
    "stale",
    "analysis_id",
    "mode",
    "pathway_label",
    "separation_step",
    "segregation_step",
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def footprint(path):
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    st = path.stat()
    return dict(path=str(path), exists=True, size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha(path))


def source_footprints(db):
    return {
        name: footprint(Path(str(db) + suffix)) for name, suffix in (("database", ""), ("wal", "-wal"), ("shm", "-shm"))
    }


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_scalars(db):
    paths = ",".join("'$." + name + "'" for name in FIELDS)
    query = f"SELECT json_extract(body,{paths}) FROM documents WHERE namespace=? ORDER BY key"
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        con.execute("PRAGMA query_only=1")
        if con.execute("PRAGMA query_only").fetchone()[0] != 1:
            raise RuntimeError("source connection is not query_only")
        rows = [dict(zip(FIELDS, json.loads(value))) for (value,) in con.execute(query, ("ehk-paper-statistics-v3",))]
        protocols = [
            (ident, json.loads(protocol))
            for ident, protocol in con.execute(
                "SELECT DISTINCT json_extract(body,'$.analysis_id'),json_extract(body,'$.protocol') FROM documents WHERE namespace=?",
                ("ehk-paper-statistics-v3",),
            )
        ]
    finally:
        con.close()
    fields = (
        "metrics",
        "endpoint_complement",
        "common_statistics",
        "metric_revision",
        "metadata_source",
        "first_passage",
        "opinion_peak_distance",
        "leiden_seed",
        "community_partition",
        "triad_count",
        "active_threshold",
        "min_inactive_value",
        "extra_statistics",
        "versions",
        "native_probe",
    )
    contracts = {ident: {name: protocol.get(name) for name in fields} for ident, protocol in protocols}
    if not (set(contracts) == ANALYSIS_IDS):
        raise ValueError("source analysis identities differ from the recorded data1 contract")
    encoded = {json.dumps(value, sort_keys=True, separators=(",", ":")) for value in contracts.values()}
    if not (len(encoded) == 1):
        raise ValueError("recorded measurement contracts differ across analysis IDs")
    contract_sha = hashlib.sha256(next(iter(encoded)).encode()).hexdigest()
    return rows, contract_sha


def validate_rows(rows):
    if len(rows) != 12288 or len({r["name"] for r in rows}) != 12288:
        raise ValueError("data1 requires 12,288 distinct original run identities")
    for r in rows:
        if not (r["origin"] == "original-data1" and r["analysis_id"] in ANALYSIS_IDS):
            raise ValueError("unexpected data1 origin or analysis identity")
        if not (r["complete"] is True and r["stale"] is False):
            raise ValueError("data1 contains an incomplete or stale measurement")
        if not (r["metric_revision"] == 6 and r["endpoint_complement"] is True):
            raise ValueError("data1 requires metric revision 6 with endpoint complement")
        if not (r["mode"] == "gradation" and r["tolerance"] == 0.45):
            raise ValueError("data1 requires the epsilon=.45 gradation scan")
        if not (r["decay"] in GRID and r["rewiring"] in GRID):
            raise ValueError("data1 contains off-grid alpha or q")
        if r["repost_rate"] not in (0.0, 0.1, 0.25, 0.5):
            raise ValueError("data1 contains an unsupported repost probability")
        if r["recsys_type"] not in POLICIES:
            raise ValueError("data1 contains an unsupported recommendation algorithm")
        if r["post_retain_count"] not in ((0,) if r["recsys_type"] == "StructureM9" else (0, 2, 6)):
            raise ValueError("data1 contains an unsupported policy/history combination")
        if not (isinstance(r["pathway_integral"], (int, float)) and math.isfinite(r["pathway_integral"])):
            raise ValueError("data1 requires finite numeric pathway integrals")
    groups = defaultdict(list)
    for r in rows:
        groups[base_key(r)].append(r)
    if not (len(groups) == 1024):
        raise ValueError("data1 must contain exactly 1024 base strata")
    for group in groups.values():
        if not (len(group) == 12):
            raise ValueError("data1 base strata must contain exactly 12 independent runs")
        repeats = {int(re.match(r"s_grad_sim(\d+)_", r["name"]).group(1)) for r in group}
        if not (repeats == set(range(12))):
            raise ValueError("data1 replicate identities must cover 0 through 11 once per stratum")
    return groups


def base_key(row):
    return (row["recsys_type"], row["post_retain_count"], row["repost_rate"], row["decay"], row["rewiring"])


def in_scope(key, scope):
    policy, history, p, _, _ = key
    if scope == "pooled_original_design":
        return True
    if history != 0:
        return False
    return scope == "kh0_all_p" or p == float(scope.removeprefix("kh0_p"))


def point_crossing(values, cutoff):
    nonmonotone = bool(np.any(np.diff(values) < 0))
    if values[0] >= cutoff:
        return dict(status="below_q_range", q_star=None, q_low=None, q_high=None, nonmonotone=nonmonotone)
    ups = np.flatnonzero((values[:-1] < cutoff) & (values[1:] >= cutoff))
    if len(ups) != 1:
        return dict(
            status="multiple_upcrossings" if len(ups) else "above_q_range",
            q_star=None,
            q_low=None,
            q_high=None,
            nonmonotone=nonmonotone,
        )
    i = int(ups[0])
    weight = (cutoff - values[i]) / (values[i + 1] - values[i])
    return dict(
        status="interpolated",
        q_star=float(10 ** ((1 - weight) * math.log10(GRID[i]) + weight * math.log10(GRID[i + 1]))),
        q_low=float(GRID[i]),
        q_high=float(GRID[i + 1]),
        nonmonotone=nonmonotone,
    )


def boot_crossings(values, cutoff):
    initial = values[:, 0] >= cutoff
    ups = (values[:, :-1] < cutoff) & (values[:, 1:] >= cutoff)
    number = ups.sum(axis=1)
    valid = ~initial & (number == 1)
    result = np.full(len(values), np.nan)
    selected = np.flatnonzero(valid)
    i = np.argmax(ups[valid], axis=1)
    low, high = values[selected, i], values[selected, i + 1]
    weight = (cutoff - low) / (high - low)
    result[valid] = 10 ** ((1 - weight) * np.log10(GRID[i]) + weight * np.log10(GRID[i + 1]))
    status = dict(
        bootstrap_estimable_fraction=float(valid.mean()),
        bootstrap_below_q_range_fraction=float(initial.mean()),
        bootstrap_above_q_range_fraction=float((~initial & (number == 0)).mean()),
        bootstrap_multiple_upcrossings_fraction=float((~initial & (number > 1)).mean()),
        bootstrap_nonmonotone_fraction=float(np.any(np.diff(values, axis=1) < 0, axis=1).mean()),
    )
    return result, status


def interval(values):
    finite = values[np.isfinite(values)]
    return (float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))) if len(finite) else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--database", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--prediction-dex", type=float, default=-0.36269334072702614)
    ap.add_argument("--analytic-prediction-dex", type=float, default=-0.35998423014029796)
    ap.add_argument("--alpha-match-factor", type=float, default=0.09143636089090276 / 0.04017011666592615)
    ap.add_argument("--q-match-factor", type=float, default=0.9873125 / 0.9998437500000007)
    args = ap.parse_args()
    if args.bootstrap < 100:
        ap.error("at least 100 bootstrap replicates required")
    args.database = resolve_path(args.database, base=Path.cwd())
    args.output = args.output.expanduser().resolve()
    reject_output_overlap(args.output, (args.database, REPOSITORY_ROOT / "src", REPOSITORY_ROOT / "experiments"))
    if (args.output / "data1_analysis_manifest.json").exists():
        raise ValueError("use a new output directory; completed analyses are immutable")
    before = source_footprints(args.database)
    if not (before["database"]["sha256"] == EXPECTED_DB_SHA):
        raise ValueError("source differs from the formal data1 receipt")
    if before["wal"]["exists"] and before["wal"]["size"]:
        raise ValueError("nonempty source WAL requires an authenticated snapshot; immutable must not ignore it")
    started = datetime.now(timezone.utc).isoformat()
    rows, contract_sha = read_scalars(args.database)
    groups = validate_rows(rows)
    rng = np.random.default_rng(args.seed)
    base_boot = {}
    for key in sorted(groups):
        vals = np.array([r["pathway_integral"] for r in groups[key]], dtype=float)
        draws = rng.integers(0, len(vals), size=(args.bootstrap, len(vals)))
        base_boot[key] = dict(mean=vals[draws].mean(axis=1), high=(vals[draws] >= 0.6).mean(axis=1))

    cells, endpoints, boundaries, contrasts, matched = [], [], [], [], []
    for scope in SCOPES:
        point = {policy: {kind: np.empty((8, 8)) for kind in ("mean", "high")} for policy in POLICIES}
        bootstrap = {
            policy: {kind: np.empty((args.bootstrap, 8, 8)) for kind in ("mean", "high")} for policy in POLICIES
        }
        for policy in POLICIES:
            for j, alpha in enumerate(GRID):
                for i, q in enumerate(GRID):
                    keys = [k for k in groups if k[0] == policy and k[3] == alpha and k[4] == q and in_scope(k, scope)]
                    cell = [r for k in keys for r in groups[k]]
                    if not (cell):
                        raise ValueError("a required data1 scope contains an empty grid cell")
                    vals = np.array([r["pathway_integral"] for r in cell], dtype=float)
                    stats = dict(
                        scope=scope,
                        policy=policy,
                        alpha=float(alpha),
                        q=float(q),
                        n=len(cell),
                        mean_iw=float(vals.mean()),
                        sd_iw=float(vals.std(ddof=1)),
                        min_iw=float(vals.min()),
                        max_iw=float(vals.max()),
                        iw_above_one_n=int((vals > 1).sum()),
                        high_iw_cutoff=0.6,
                        high_iw_share=float((vals >= 0.6).mean()),
                    )
                    for kind in ("mean", "high"):
                        boot = sum(len(groups[k]) / len(cell) * base_boot[k][kind] for k in keys)
                        bootstrap[policy][kind][:, j, i] = boot
                        point[policy][kind][j, i] = stats["mean_iw" if kind == "mean" else "high_iw_share"]
                        lo, hi = interval(boot)
                        prefix = "mean_iw" if kind == "mean" else "high_share"
                        stats[prefix + "_ci_low"], stats[prefix + "_ci_high"] = lo, hi
                    peaks = Counter(r["last_opinion_peak_count"] for r in cell)
                    stats.update(
                        peak_1_n=peaks[1],
                        peak_2_n=peaks[2],
                        peak_3plus_n=sum(n for k, n in peaks.items() if k is not None and k >= 3),
                        peaks_unknown_n=peaks[None],
                    )
                    cells.append(stats)
                    for group in ("single_peak", "multiple_peaks"):
                        chosen = [
                            r["pathway_integral"]
                            for r in cell
                            if r["last_opinion_peak_count"] is not None
                            and (
                                (r["last_opinion_peak_count"] == 1)
                                if group == "single_peak"
                                else (r["last_opinion_peak_count"] >= 2)
                            )
                        ]
                        endpoints.append(
                            dict(
                                scope=scope,
                                policy=policy,
                                alpha=float(alpha),
                                q=float(q),
                                endpoint_group=group,
                                n=len(chosen),
                                mean_iw=float(np.mean(chosen)) if chosen else None,
                                sd_iw=float(np.std(chosen, ddof=1)) if len(chosen) > 1 else None,
                                selection_is_post_treatment=True,
                            )
                        )
        for definition, kind, cutoff in DEFINITIONS:
            point_boundaries = {policy: [] for policy in POLICIES}
            bootstrap_boundaries = {policy: [] for policy in POLICIES}
            for j, alpha in enumerate(GRID):
                policy_results = {}
                for policy in POLICIES:
                    pt = point_crossing(point[policy][kind][j], cutoff)
                    boot, status = boot_crossings(bootstrap[policy][kind][:, j, :], cutoff)
                    lo, hi = interval(boot)
                    boundaries.append(
                        dict(
                            scope=scope,
                            definition=definition,
                            policy=policy,
                            alpha=float(alpha),
                            **pt,
                            q_ci_conditional_low=lo,
                            q_ci_conditional_high=hi,
                            bootstrap_replicates=args.bootstrap,
                            **status,
                        )
                    )
                    policy_results[policy] = (pt, boot, status)
                    point_boundaries[policy].append(pt["q_star"])
                    bootstrap_boundaries[policy].append(boot)
                s, o = (policy_results[p] for p in POLICIES)
                joint = np.isfinite(s[1]) & np.isfinite(o[1])
                delta = np.log10(o[1][joint] / s[1][joint])
                lo, hi = interval(delta)
                ps, po = s[0]["q_star"], o[0]["q_star"]
                d = math.log10(po / ps) if ps is not None and po is not None else None
                contrasts.append(
                    dict(
                        scope=scope,
                        definition=definition,
                        alpha=float(alpha),
                        q_structure=ps,
                        q_opinion=po,
                        delta_D=d,
                        delta_D_ci_conditional_low=lo,
                        delta_D_ci_conditional_high=hi,
                        prediction_dex=args.prediction_dex,
                        residual_dex=d - args.prediction_dex if d is not None else None,
                        residual_ci_conditional_low=lo - args.prediction_dex if lo is not None else None,
                        residual_ci_conditional_high=hi - args.prediction_dex if hi is not None else None,
                        analytic_prediction_dex=args.analytic_prediction_dex,
                        residual_using_analytic_dex=d - args.analytic_prediction_dex if d is not None else None,
                        observed_factor=ps / po if ps is not None and po is not None else None,
                        bootstrap_replicates=args.bootstrap,
                        joint_estimable_n=int(joint.sum()),
                        joint_estimable_fraction=float(joint.mean()),
                        structure_estimable_fraction=s[2]["bootstrap_estimable_fraction"],
                        opinion_estimable_fraction=o[2]["bootstrap_estimable_fraction"],
                    )
                )
            # Match both initial activities: alpha_O=alpha_S*m_S/m_O and
            # q_O=q_S*h_S/h_O. Interpolate the observed Opinion boundary only
            # between two estimable alpha points; never cross censored gaps.
            for j, alpha_s in enumerate(GRID):
                alpha_o = float(alpha_s * args.alpha_match_factor)
                ps = point_boundaries["StructureM9"][j]
                status, lower, upper, po = "outside_alpha_range", None, None, None
                valid = np.zeros(args.bootstrap, dtype=bool)
                draws = np.array([], dtype=float)
                if GRID[0] <= alpha_o <= GRID[-1]:
                    upper = min(int(np.searchsorted(GRID, alpha_o, side="right")), len(GRID) - 1)
                    lower = upper - 1
                    weight = (math.log10(alpha_o) - math.log10(GRID[lower])) / (
                        math.log10(GRID[upper]) - math.log10(GRID[lower])
                    )
                    lower_q, upper_q = (point_boundaries["OpinionM9"][i] for i in (lower, upper))
                    if ps is None:
                        status = "structure_boundary_unestimable"
                    elif lower_q is None or upper_q is None:
                        status = "opinion_alpha_bracket_unestimable"
                    else:
                        status = "interpolated"
                        po = 10 ** ((1 - weight) * math.log10(lower_q) + weight * math.log10(upper_q))
                    sb = bootstrap_boundaries["StructureM9"][j]
                    lb, ub = (bootstrap_boundaries["OpinionM9"][i] for i in (lower, upper))
                    valid = np.isfinite(sb) & np.isfinite(lb) & np.isfinite(ub)
                    ob = 10 ** ((1 - weight) * np.log10(lb[valid]) + weight * np.log10(ub[valid]))
                    draws = np.log10(ob / (sb[valid] * args.q_match_factor))
                lo, hi = interval(draws)
                expected = ps * args.q_match_factor if ps is not None else None
                matched.append(
                    dict(
                        scope=scope,
                        definition=definition,
                        alpha_structure=float(alpha_s),
                        alpha_opinion_matched=alpha_o,
                        alpha_match_factor=args.alpha_match_factor,
                        q_match_factor=args.q_match_factor,
                        status=status,
                        alpha_opinion_bracket_low=float(GRID[lower]) if lower is not None else None,
                        alpha_opinion_bracket_high=float(GRID[upper]) if upper is not None else None,
                        q_structure_boundary=ps,
                        q_opinion_required_by_initial_match=expected,
                        q_opinion_boundary_interpolated=po,
                        log_q_residual=math.log10(po / expected) if po is not None and expected is not None else None,
                        log_q_residual_ci_conditional_low=lo,
                        log_q_residual_ci_conditional_high=hi,
                        bootstrap_replicates=args.bootstrap,
                        joint_estimable_n=int(valid.sum()),
                        joint_estimable_fraction=float(valid.mean()),
                    )
                )
    after = source_footprints(args.database)
    if before != after:
        raise RuntimeError("source DB or existing sidecar identity changed during read-only analysis")
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cells": args.output / "data1_cell_summary.csv",
        "endpoints": args.output / "data1_endpoint_cell_summary.csv",
        "boundaries": args.output / "data1_boundaries.csv",
        "contrasts": args.output / "data1_boundary_contrasts.csv",
        "matched_activity": args.output / "data1_matched_activity_contrasts.csv",
    }
    for name, values in [
        ("cells", cells),
        ("endpoints", endpoints),
        ("boundaries", boundaries),
        ("contrasts", contrasts),
        ("matched_activity", matched),
    ]:
        write_csv(outputs[name], values)
    availability = {
        name: sum(r[name] is not None for r in rows)
        for name in ("last_opinion_peak_count", "pathway_label", "separation_step", "segregation_step")
    }
    for snapshot in (before, after):
        for info in snapshot.values():
            info["path"] = portable_path(info["path"], base=args.output)
    manifest = dict(
        schema="ehk-data1-main-scan-residual-v2",
        path_base="manifest-directory",
        started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        source_before=before,
        source_after=after,
        source_unchanged=True,
        sqlite_uri_options="mode=ro&immutable=1",
        query_only=True,
        source_db_matches_formal_receipt=True,
        analysis_id_counts=dict(Counter(r["analysis_id"] for r in rows)),
        measurement_contract_sha256=contract_sha,
        measurement_contracts_equal=True,
        origin="original-data1",
        rows=len(rows),
        base_cells=len(groups),
        runs_per_base_cell=12,
        grid=GRID.tolist(),
        scopes=list(SCOPES),
        metric_revision=6,
        endpoint_complement=True,
        scalar_fields_only=True,
        state_arrays_decoded=False,
        per_run_scalar_cache_written=False,
        iw_clipped=False,
        availability=availability,
        bootstrap=dict(
            replicates=args.bootstrap,
            seed=args.seed,
            rng="numpy.default_rng / PCG64",
            unit="independent run within policy/history/repost/alpha/q (data1 only)",
            mixture="observed history/repost stratum weights preserved",
            algorithm_pairing=False,
            native_coefficient_uncertainty_propagated=False,
            interval="2.5/97.5 percentiles conditional on estimable crossings; fractions separately reported",
        ),
        boundary_rule="unique upward crossing in log10(q); initially-above, unobserved and multiple crossings retained as statuses; no isotonic fit",
        endpoint_sensitivity="post-treatment descriptive subgroup means only; no causal or boundary claims",
        initial_prediction_dex=args.prediction_dex,
        analytic_prediction_dex=args.analytic_prediction_dex,
        matched_initial_activity=dict(
            alpha_factor=args.alpha_match_factor,
            q_factor=args.q_match_factor,
            implied_delta_dex=math.log10(args.q_match_factor / args.alpha_match_factor),
            alpha_interpolation="log(alpha)-log(q_boundary); two valid adjacent endpoints required",
        ),
        source_code_sha256=source_hashes([Path(__file__)], root=REPOSITORY_ROOT),
        outputs={
            name: dict(path=portable_path(path, base=args.output), sha256=sha(path), bytes=path.stat().st_size)
            for name, path in outputs.items()
        },
    )
    (args.output / "data1_analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                rows=len(rows),
                cells=len(cells),
                boundaries=len(boundaries),
                contrasts=len(contrasts),
                source_unchanged=True,
                availability=availability,
            ),
            indent=2,
        )
    )
    for r in contrasts:
        if r["definition"] == "mean_iw_0.6" and r["alpha"] in (0.03, 0.05, 0.1):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
