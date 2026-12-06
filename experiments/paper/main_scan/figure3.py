"""Seven-panel Figure 3 from immutable saved statistics and initial calibration.

The default scope pools the original history design with equal run weights;
the explicit zero scope compares k_h=0 in both algorithms. Panel g uses the
same scope and compares mean-Iw contours with the initial R/V displacement.
This entry reads scalar fields only, never starts simulations or opens raw runs,
and never copies exports into the manuscript's figure directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common.io.references import portable_path, resolve_path, source_hashes
from common.plotting import setup_paper_params
from common.storage.documents import decode_document
from ehk.analysis.models import AnalysisProtocol
from ehk.analysis.records import ScenarioStatistics, StatisticsStore
from ehk.analysis.selection import measurement_protocol, recorded_endpoint_complement
from ehk.metrics.protocol import METRIC_REVISION, metric_protocol
from experiments.paper.main_scan import design, plot
from experiments.paper.mechanisms.network_structure.grouped_summary import HISTORY_SCOPES, history_in_scope
from experiments.paper.paths import MAIN_SCAN_OUTPUT

POLICIES = ("StructureM9", "OpinionM9")
GRID = np.asarray(design.REWIRING_AXIS, dtype=float)
SCALARS = (
    "name",
    "origin",
    "mode",
    "schema",
    "analysis_id",
    "complete",
    "stale",
    "metric_revision",
    "endpoint_complement",
    "tolerance",
    "decay",
    "rewiring",
    "repost_rate",
    "recsys_type",
    "post_retain_count",
    "pathway_integral",
    "p_backdrop",
    "last_opinion_peak_count",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_state(databases):
    state = {}
    for database in databases:
        for suffix in ("", "-wal", "-shm"):
            path = Path(str(database) + suffix)
            stat = path.stat() if path.exists() else None
            state[str(path)] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha(path)) if stat else None
    return state


def portable_source_state(state, *, base):
    """Persist snapshot locations relative to their owning receipt."""
    return {portable_path(path, base=base): info for path, info in state.items()}


def validate_source_snapshot(current, recorded, *, base):
    """Authenticate relocated DB bytes; live before/after checks own sidecars.

    The shared resolver also reads frozen absolute references through explicit
    relocation maps. Modification times and SQLite sidecars are local state,
    not scientific source identities.
    """

    def content(state):
        return {
            path: {field: info[field] for field in ("bytes", "sha256")}
            for path, info in state.items()
            if info is not None and not path.endswith(("-wal", "-shm"))
        }

    expected = {str(resolve_path(path, base=base)): info for path, info in recorded.items()}
    if content(current) != content(expected):
        raise ValueError("databases differ from the Figure 3 source snapshot")


def output_manifest(paths, *, base):
    return {portable_path(path, base=base): dict(bytes=path.stat().st_size, sha256=sha(path)) for path in paths}


def read_scalar_statistics(databases, *, origins=None, analysis_ids=None):
    """Select the figure fields without decompressing any saved trajectory array.

    Scientific compatibility uses the same typed protocol contract as the main
    figure reader. Source/revision selection is explicit and duplicate physical
    run identities are rejected rather than silently deduplicated.
    """
    for selection in (origins, analysis_ids):
        if selection is not None and (
            isinstance(selection, str)
            or not selection
            or any(not isinstance(value, str) or not value.strip() for value in selection)
            or len(set(selection)) != len(selection)
        ):
            raise ValueError("source selections must be nonempty distinct names")
    where = "namespace=? AND json_extract(body,'$.mode')='gradation'"
    parameters = [StatisticsStore.namespace]
    for field, selection in (("origin", origins), ("analysis_id", analysis_ids)):
        if selection is not None:
            where += f" AND json_extract(body,'$.{field}') IN ({','.join('?' for _ in selection)})"
            parameters.extend(selection)
    rows, protocols, seen = [], {}, set()
    for database in databases:
        database = Path(database).resolve(strict=True)
        wal = Path(str(database) + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise ValueError(f"nonempty WAL cannot be ignored by immutable reading: {wal}")
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
            connection.execute("PRAGMA query_only=ON")
            # Cache distinct contracts rather than repeating them per document.
            for ident, raw in connection.execute(
                "SELECT DISTINCT json_extract(body,'$.analysis_id'),json_extract(body,'$.protocol') "
                f"FROM documents WHERE {where}",
                parameters,
            ):
                protocol = AnalysisProtocol.from_wire(json.loads(raw)) if raw else None
                key = (database, ident)
                if key in protocols and protocols[key] != protocol:
                    raise ValueError("one analysis ID has conflicting recorded protocols")
                protocols[key] = protocol
            paths = ",".join("'$." + field + "'" for field in SCALARS)
            for (raw,) in connection.execute(
                f"SELECT json_extract(body,{paths}) FROM documents WHERE {where} ORDER BY key", parameters
            ):
                values = dict(zip(SCALARS, decode_document(json.loads(raw))))
                row = ScenarioStatistics(**values, protocol=protocols[(database, values["analysis_id"])])
                identity = row.origin, row.name
                if identity in seen:
                    raise ValueError(f"duplicate source identity: {identity}")
                seen.add(identity)
                rows.append(row)
    if not rows:
        raise ValueError("no selected gradation statistics")
    available_origins = {row.origin for row in rows}
    if origins is None and len(available_origins) != 1:
        raise ValueError("multiple origins require an explicit --origin selection")
    if origins is not None and set(origins) != available_origins:
        raise ValueError("requested origins have no matching statistics")
    if analysis_ids is not None and set(analysis_ids) != {row.analysis_id for row in rows}:
        raise ValueError("requested analysis IDs have no matching statistics")
    contracts = []
    for row in rows:
        if row.schema != 3 or row.complete is not True or row.stale is not False:
            raise ValueError(f"incomplete, stale or unsupported statistics: {row.name}")
        complement = recorded_endpoint_complement(row)
        if (
            row.metric_revision != METRIC_REVISION
            or type(complement) is not bool
            or row.protocol is None
            or row.protocol.metrics != metric_protocol(endpoint_complement=complement)
        ):
            raise ValueError(f"obsolete or missing metric protocol: {row.name}")
        contract = measurement_protocol(row.protocol)
        if contracts and contract != contracts[0]:
            raise ValueError("incompatible recorded analysis protocols")
        if not contracts:
            contracts.append(contract)
    return sorted(rows, key=lambda row: (row.origin, row.name, row.analysis_id))


def read_calibration(path):
    """Read h,m from the default ER/uniform one-step Go calibration summary."""
    with path.open(newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if float(row["epsilon"]) == 0.45
            and float(row["k_n"]) == 15
            and int(row["k_r"]) == 10
            and int(row["n"]) == 500
            and float(row["alpha"]) == 0.05
            and float(row["q"]) == 0.05
            and row["metric"] in ("h", "m")
        ]
    result = {}
    for policy in POLICIES:
        result[policy] = {}
        for metric in ("h", "m"):
            selected = [row for row in rows if row["policy"] == policy and row["metric"] == metric]
            values = {float(row["mean"]) for row in selected}
            if len(values) != 1 or not math.isfinite(next(iter(values))) or next(iter(values)) <= 0:
                raise ValueError(f"calibration missing or ambiguous: {policy}, {metric}")
            result[policy][metric] = values.pop()
            result[policy]["repeats"] = int(selected[0]["repeats"])
    return result


def contour_crossing(values, cutoff):
    """Unique upward crossing, interpolated on log q; no extrapolation."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return "missing_cell", None
    if values[0] >= cutoff:
        return "below_q_range", None
    crossings = np.flatnonzero((values[:-1] < cutoff) & (values[1:] >= cutoff))
    if len(crossings) != 1:
        return ("multiple_upcrossings" if len(crossings) else "above_q_range"), None
    i = crossings[0]
    weight = (cutoff - values[i]) / (values[i + 1] - values[i])
    return "interpolated", float(10 ** ((1 - weight) * np.log10(GRID[i]) + weight * np.log10(GRID[i + 1])))


def initial_activity_contours(rows, *, p, cutoff, replicates, seed, history_scope="zero"):
    if history_scope not in HISTORY_SCOPES:
        raise ValueError(f"unknown history scope: {history_scope}")
    rng = np.random.default_rng(seed)
    output = []
    for policy in POLICIES:
        for alpha in design.INFLUENCE_AXIS:
            own = [
                row
                for row in rows
                if row.recsys_type == policy
                and history_in_scope(policy, row.post_retain_count, history_scope)
                and row.repost_rate == p
                and row.decay == alpha
                and row.pathway_integral is not None
                and math.isfinite(row.pathway_integral)
            ]
            histories = sorted({row.post_retain_count for row in own})
            strata = [
                {
                    history: np.asarray(
                        [row.pathway_integral for row in own if row.rewiring == q and row.post_retain_count == history]
                    )
                    for history in histories
                }
                for q in GRID
            ]
            groups = [np.concatenate(list(cell.values())) if cell else np.array([]) for cell in strata]
            means = np.array([group.mean() if len(group) else np.nan for group in groups])
            status, point = contour_crossing(means, cutoff)
            draws = np.full((replicates, len(GRID)), np.nan)
            for column, (cell, group) in enumerate(zip(strata, groups)):
                if not len(group):
                    continue
                totals = np.zeros(replicates)
                for values in cell.values():
                    if len(values):
                        totals += values[rng.integers(len(values), size=(replicates, len(values)))].sum(axis=1)
                draws[:, column] = totals / len(group)
            crossings = [contour_crossing(draw, cutoff) for draw in draws]
            valid = np.array([q for _, q in crossings if q is not None])
            low, high = np.quantile(valid, [0.025, 0.975]) if len(valid) else (None, None)
            output.append(
                dict(
                    policy=policy,
                    alpha=alpha,
                    p=p,
                    cutoff=cutoff,
                    status=status,
                    q_star=point,
                    q_ci_conditional_low=low,
                    q_ci_conditional_high=high,
                    bootstrap_estimable_fraction=len(valid) / replicates,
                    bootstrap_status_counts=dict(Counter(status for status, _ in crossings)),
                    n_by_q=[len(group) for group in groups],
                    n_by_q_by_history={str(history): [len(cell[history]) for cell in strata] for history in histories},
                )
            )
    return output


def render_activity_panel(axis, contours, coefficients, *, p, history_scope="zero"):
    s, o = (coefficients[policy] for policy in POLICIES)
    factor = (s["h"] / s["m"]) / (o["h"] / o["m"])
    for policy, color, label in zip(POLICIES, ("#246EA6", "#D47727"), ("Structure observed", "Opinion observed")):
        selected = [row for row in contours if row["policy"] == policy]
        xs = np.array([row["alpha"] for row in selected])
        ys = np.array([row["q_star"] if row["q_star"] is not None else np.nan for row in selected])
        axis.plot(xs, ys, color=color, lw=1.7, label=label)
        for x, y, row in zip(xs, ys, selected):
            if not np.isfinite(y):
                continue
            low, high = row["q_ci_conditional_low"], row["q_ci_conditional_high"]
            if low is not None:
                axis.plot([x, x], [low, high], color=color, lw=0.85, alpha=0.7)
            axis.plot(x, y, "o", ms=4, mec=color, mfc=color if row["bootstrap_estimable_fraction"] >= 0.95 else "white")
        if policy == "StructureM9":
            pred_x, pred_y = xs, ys * factor
    axis.plot(pred_x, pred_y, color="#D47727", ls="--", lw=1.7, label="Initial-ratio prediction")
    axis.set(
        xscale="log",
        yscale="log",
        xlim=(0.005, 1.0),
        ylim=(0.005, 1.0),
        xlabel=r"influence ($\alpha$)",
        ylabel=r"$q^*$",
    )
    ticks, labels = [0.005, 0.01, 0.03, 0.1, 0.3, 1.0], [".005", ".01", ".03", ".1", ".3", "1"]
    axis.set_xticks(ticks, labels)
    axis.set_yticks(ticks, labels)
    axis.set_box_aspect(1)
    axis.tick_params(labelsize=12)
    axis.xaxis.label.set_size(14)
    axis.yaxis.label.set_size(14)
    axis.minorticks_off()
    axis.grid(color=".9", lw=0.5)
    axis.set_title("(g) Initial activity prediction", loc="left", fontsize=14)
    axis.legend(loc="upper left", frameon=False, fontsize=11)
    history_label = r"$k_h=0$" if history_scope == "zero" else r"pooled $k_h$"
    axis.text(
        0.5,
        -0.23,
        rf"Mean $I_w=0.6$; {history_label}, $p={p:g}$" + "\n" + rf"$q^*_{{O,\mathrm{{pred}}}}={factor:.3f}q^*_S$",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        linespacing=1.6,
    )


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, action="append", required=True)
    parser.add_argument("--origin", action="append")
    parser.add_argument("--analysis-id", action="append")
    parser.add_argument("--calibration", type=Path, required=True, help="Initial Go one-step summary.csv (h,m means).")
    parser.add_argument("--output", type=Path, default=MAIN_SCAN_OUTPUT.resolve() / "initial_activity")
    parser.add_argument("--history-scope", choices=HISTORY_SCOPES, default="original-design")
    parser.add_argument("--activity-repost-rate", type=float, default=0.0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args(argv)
    if args.bootstrap < 100:
        parser.error("require at least 100 bootstrap draws")
    databases = tuple(resolve_path(path, base=Path.cwd()).resolve(strict=True) for path in args.database)
    args.calibration = resolve_path(args.calibration, base=Path.cwd())
    before = source_state(databases)
    rows = read_scalar_statistics(databases, origins=args.origin, analysis_ids=args.analysis_id)
    selected = [
        row
        for row in rows
        if row.name.startswith("s_grad")
        and row.recsys_type in POLICIES
        and history_in_scope(row.recsys_type, row.post_retain_count, args.history_scope)
    ]
    if not selected or any(row.tolerance != 0.45 for row in selected):
        raise ValueError("Figure 3 calibration requires the epsilon=.45 main scan")
    coefficients = read_calibration(args.calibration)
    contours = initial_activity_contours(
        selected,
        p=args.activity_repost_rate,
        cutoff=0.6,
        replicates=args.bootstrap,
        seed=args.seed,
        history_scope=args.history_scope,
    )
    if not any(row["q_star"] is not None for row in contours):
        raise ValueError("no estimable initial-activity comparison in the selected data")
    setup_paper_params()
    metrics = [
        plot.HeatmapMetric(
            lambda row: row.pathway_integral if row.pathway_integral is not None else np.nan,
            "$I_w$",
            plot.IW_SCALE,
            plot.IW_DIFFERENCE_SCALE,
        ),
        plot.HeatmapMetric(
            lambda row: row.p_backdrop if row.p_backdrop is not None else np.nan,
            r"TV($I_p$), #P=1",
            plot.TV_SCALE,
            plot.TV_DIFFERENCE_SCALE,
            peaks=1,
        ),
    ]
    figure = plot.plot_combined_heatmaps(
        selected,
        metrics,
        history_scope=args.history_scope,
        with_std=False,
        right_panel=lambda axis: render_activity_panel(
            axis, contours, coefficients, p=args.activity_repost_rate, history_scope=args.history_scope
        ),
    )
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    stem = figures / "grad_and_pol_trad_index"
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(stem.with_suffix(".png"), dpi=175, bbox_inches="tight", pil_kwargs={"optimize": True})
    plt.close(figure)
    plot.write_heatmap_caption(
        figures / "grad_and_pol_trad_index_caption.txt",
        rows,
        metrics,
        history_scope=args.history_scope,
        databases=databases,
    )
    with (figures / "grad_and_pol_trad_index_caption.txt").open("a") as stream:
        stream.write(
            "\nPanel (g), square axis at right: observed mean-Iw=.6 contours and the initial activity-ratio prediction; "
            f"history scope={args.history_scope}, p={args.activity_repost_rate:g}. "
            "Both logarithmic axes have the same [.005,1] range and ticks.\n"
            "Unique upward crossings are interpolated in log(q); below-range, absent, missing-cell "
            "and multiple-upcrossing cases remain unestimated.\n"
            f"Bars: conditional 95% within-cell independent-run bootstrap intervals ({args.bootstrap} draws), "
            "stratified by history to preserve the observed history weights. "
            "Hollow markers: <95% estimable draws. Calibration and interpolation uncertainty excluded.\n"
            "The prediction rescales the observed Structure contour; it matches the initial R/V ratio "
            "at fixed alpha, not both absolute activities or their full time courses.\n"
        )
    cells = []
    summaries = {}
    for policy in POLICIES:
        own = [row for row in selected if row.recsys_type == policy]
        diagonal = [
            row.pathway_integral
            for row in own
            if row.decay == row.rewiring and row.pathway_integral is not None and math.isfinite(row.pathway_integral)
        ]
        single = [
            row.p_backdrop
            for row in plot._heatmap_rows(own, policy, 1, history_scope=args.history_scope)
            if row.p_backdrop is not None and math.isfinite(row.p_backdrop)
        ]
        summaries[policy] = dict(
            n=len(own),
            diagonal_n=len(diagonal),
            diagonal_mean_iw=float(np.mean(diagonal)) if diagonal else None,
            single_peak_n=len(single),
            single_peak_mean_tv=float(np.mean(single)) if single else None,
        )
        for metric in metrics:
            own_metric = plot._heatmap_rows(selected, policy, metric.peaks, history_scope=args.history_scope)
            for alpha in design.INFLUENCE_AXIS:
                for q in GRID:
                    values = np.array(
                        [metric.measure(row) for row in own_metric if row.decay == alpha and row.rewiring == q]
                    )
                    values = values[np.isfinite(values)]
                    cells.append(
                        dict(
                            policy=policy,
                            metric=metric.label,
                            alpha=alpha,
                            q=q,
                            n=len(values),
                            mean=float(values.mean()) if len(values) else None,
                            sd=float(values.std()) if len(values) else None,
                        )
                    )
    write_csv(args.output / "cells.csv", cells)
    write_csv(args.output / "activity_contours.csv", contours)
    after = source_state(databases)
    if before != after:
        raise RuntimeError("input DB or existing sidecar changed during immutable reading")
    s, o = (coefficients[policy] for policy in POLICIES)
    summary = dict(
        schema="ehk-figure3-initial-activity-v1",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        path_base="manifest-directory",
        source_before=portable_source_state(before, base=args.output),
        source_after=portable_source_state(after, base=args.output),
        source_unchanged=True,
        source_rows=len(rows),
        selected_rows=len(selected),
        selected_no_history_rows=sum(row.post_retain_count == 0 for row in selected),
        origins=dict(Counter(row.origin for row in rows)),
        analysis_ids=dict(Counter(row.analysis_id for row in rows)),
        metric_revision=METRIC_REVISION,
        scalar_projection=True,
        raw_runs_opened=False,
        history_scope=args.history_scope,
        heatmap_repost_rates=sorted({row.repost_rate for row in selected}),
        mean_weighting="equal weight per finite run; history levels are not separately reweighted",
        activity_repost_rate=args.activity_repost_rate,
        layout="fixed-size heatmaps at left; square g with identical log axes at right",
        figure_size_inches=[float(value) for value in figure.get_size_inches()],
        activity_axis_limits=dict(x=list(figure.axes[-1].get_xlim()), y=list(figure.axes[-1].get_ylim())),
        summaries=summaries,
        calibration=dict(
            path=portable_path(args.calibration, base=args.output),
            sha256=sha(args.calibration),
            coefficients=coefficients,
        ),
        initial_prediction_factor=(s["h"] / s["m"]) / (o["h"] / o["m"]),
        bootstrap=dict(
            replicates=args.bootstrap,
            seed=args.seed,
            unit="independent run in each policy/history/alpha/q/p cell",
            stratified_by_history=True,
            paired=False,
            interval="conditional on unique in-range crossing",
            calibration_and_interpolation_uncertainty_included=False,
        ),
        contours=contours,
        source_code_path_base="model-repository",
        source_code_sha256=source_hashes(
            [Path(__file__).with_name(name) for name in ("figure3.py", "plot.py")],
            root=Path(__file__).resolve().parents[3],
        ),
        outputs={
            portable_path(path, base=args.output): dict(bytes=path.stat().st_size, sha256=sha(path))
            for path in (
                stem.with_suffix(".pdf"),
                stem.with_suffix(".png"),
                args.output / "cells.csv",
                args.output / "activity_contours.csv",
            )
        },
    )
    (args.output / "figure3_sources.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in ("source_rows", "selected_no_history_rows", "summaries", "initial_prediction_factor")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
