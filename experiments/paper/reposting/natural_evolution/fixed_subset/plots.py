"""Plot selected bridge aggregates from canonical SQLite collections.

This module never opens simulation archives or a native response archive.
SQLite aggregate products are sufficient for the current count and frequency
plots; optional entity-level event and episode products are not required.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common.io.json import atomic_json, read_json, sha
from common.io.references import portable_path, resolve_path
from common.io.tables import write_csv
from common.plotting.files import save_figure
from common.storage.tables import write_tables
from ehk.bridges import statistics, store
from ehk.bridges.statistics import CHANNELS, EVENT_FIELDS, Profile, aggregate_bins, native_edges, ratio

CHANNEL_LABELS = {"U": "compatible union", "O": "opinion", "P": "post", "S": "structural support"}
PATH_COLORS = {"PbS": "#22618e", "SbP": "#c76b24", "Unknown": "#777777"}
POLICIES = ("OpinionM9", "StructureM9")


def _identity(row):
    return row["dataset"], row["run_id"]


def _unique(rows, name):
    output = {_identity(row): row for row in rows}
    if len(output) != len(rows):
        raise ValueError("duplicate simulation identity in " + name)
    return output


def certified_pathways(
    selected,
    *,
    plan_path=None,
    labels_path=None,
    label_receipt_path=None,
    matched_plan_path=None,
    matched_identity_receipt_path=None,
):
    """Join any frozen subset without inventing labels for unauthenticated runs."""
    frozen_paths = (plan_path, labels_path, label_receipt_path)
    if matched_plan_path is not None or matched_identity_receipt_path is not None:
        if any(path is not None for path in frozen_paths):
            raise ValueError("choose either frozen cohort or matched cohort evidence")
        if matched_plan_path is None or matched_identity_receipt_path is None:
            raise ValueError("matched pathway adapter requires both its plan and identity receipt")
        from experiments.paper.reposting.natural_evolution.fixed_subset.pathway_evidence import matched_pathways

        return matched_pathways(selected, matched_plan_path, matched_identity_receipt_path)
    if any(path is None for path in frozen_paths):
        raise ValueError("frozen pathway certification requires explicit plan, labels and label receipt paths")
    selected = _unique(selected, "new scan")
    specs = _unique(read_json(plan_path)["records"], "frozen plan")
    with Path(labels_path).open(newline="", encoding="utf-8") as stream:
        labels = _unique(list(csv.DictReader(stream)), "certified pathways")
    receipt = read_json(label_receipt_path)
    evidence = _unique(receipt["records"], "prior source identity evidence")
    if receipt["sample_plan_sha256"] != sha(plan_path) or receipt["pathway_groups_sha256"] != sha(labels_path):
        raise ValueError("pathway evidence is not bound to these exact input bytes")
    if not set(selected) <= set(specs) or set(specs) != set(labels):
        raise ValueError("selected runs are not a subset of the certified frozen sample")
    joined = {}
    for key, row in selected.items():
        spec, label = specs[key], labels[key]
        for field in ("policy", "p", "alpha", "q", "replicate", "history"):
            if row.get(field) != spec[field]:
                raise ValueError("selected design differs from frozen sample: " + field)
        authenticated = str(label.get("identity_match", "")).lower() in ("true", "1")
        pathway = "Unknown"
        if authenticated:
            if str(label.get("metric_revision")) != "6":
                raise ValueError("authenticated pathway metric is not revision 6")
            pathway = "PbS" if float(label["I_w"]) < 0.6 else "SbP"
            if label.get("pathway_group") != pathway:
                raise ValueError("certified pathway contradicts its I_w value")
            match = json.loads(label["join_evidence"])
            if not evidence[key].get("identity_match") or evidence[key]["evidence"] != match:
                raise ValueError("pathway CSV contradicts prior source identity evidence")
            if match.get("selected_file_stat_matches") != len(spec["source_fingerprint_at_selection"]):
                raise ValueError("prior pathway evidence did not cover all selected files")
        else:
            match = {}
        if row.get("pathway", pathway) != pathway:
            raise ValueError("new scan pathway differs from the certified classification")
        joined[key] = dict(
            dataset=key[0],
            run_id=key[1],
            pathway=pathway,
            **{field: spec[field] for field in ("policy", "p", "alpha", "q", "replicate", "history")},
            I_w=float(label["I_w"]) if authenticated else None,
            identity_match=authenticated,
            metric_revision=6 if authenticated else None,
            certified_source_terminal=match.get("completed_step"),
        )
    return joined, dict(
        selected=len(joined),
        groups=dict(Counter(row["pathway"] for row in joined.values())),
        original_sample_plan_sha256=sha(plan_path),
        pathway_labels_sha256=sha(labels_path),
        prior_identity_receipt_sha256=sha(label_receipt_path),
        mapping="Authenticated revision-6 I_w < .6 PbS; otherwise SbP; unauthenticated Unknown",
        source_identity="Prior payload certification plus the new scanner's selected-file stat checks; no new payload hashes",
        scientific_scope="Completed-trajectory descriptive labels, not causal or first-passage labels",
    )


def quartiles(values):
    values = list(values)
    if not values:
        return dict(n=0, q1=None, median=None, q3=None, mean=None, minimum=None, maximum=None)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("run mean bridge counts must be finite and nonnegative")
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
    return dict(
        n=len(values),
        q1=float(q1),
        median=float(median),
        q3=float(q3),
        mean=float(np.mean(values)),
        minimum=min(values),
        maximum=max(values),
    )


def distribution_table(run_rows, channels, policies, pathways, ps):
    output = []
    for channel in channels:
        for policy in policies:
            for pathway in pathways:
                for p in ps:
                    rows = [
                        row
                        for row in run_rows
                        if (row["channel"], row["policy"], row["pathway"], row["p"]) == (channel, policy, pathway, p)
                    ]
                    eligible = [row for row in rows if row["eligible"]]
                    output.append(
                        dict(
                            channel=channel,
                            policy=policy,
                            pathway=pathway,
                            p=p,
                            n_selected=len(rows),
                            n_eligible=len(eligible),
                            observed_union_rounds=sum(row["observed_native_rounds"] for row in eligible),
                            unknown_holder_rounds=sum(row["unknown_holder_rounds"] for row in rows),
                            unknown_exposure_available_runs=len(rows),
                            coverage=json.dumps(dict(Counter(row["plot_status"] for row in rows)), sort_keys=True),
                            **quartiles(row["mean_n_agents"] for row in eligible),
                        )
                    )
    return output


def _positive_axis(ax, values):
    values = [value for value in values if value is not None and math.isfinite(value)]
    ax.set_yscale("symlog", base=10, linthresh=1.0)
    ax.set_ylim(0, max(values) * 1.3 if values and max(values) > 0 else 1.0)
    ax.grid(alpha=0.17)


def _save(fig, output, stem, files):
    for extension in ("png", "pdf"):
        path = output / (stem + "." + extension)
        save_figure(
            fig,
            path,
            dpi=180,
            bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None} if extension == "pdf" else None,
        )
        files.append(dict(path=path.name, sha256=sha(path), bytes=path.stat().st_size))
    plt.close(fig)


def plot_boxes(channel, rows, policies, pathways, ps, output, files):
    fig, axes = plt.subplots(
        2,
        len(policies),
        figsize=(6 * len(policies), 6.4),
        squeeze=False,
        gridspec_kw={"height_ratios": (4, 1), "hspace": 0.4},
    )
    offsets = np.linspace(-0.19, 0.19, len(pathways)) if len(pathways) > 1 else [0.0]
    for column, policy in enumerate(policies):
        ax = axes[0, column]
        sizes = []
        values_here = []
        for offset, pathway in zip(offsets, pathways):
            means, path_sizes = [], []
            for position, p in enumerate(ps):
                group = sorted(
                    [
                        row
                        for row in rows
                        if row["eligible"] and (row["policy"], row["pathway"], row["p"]) == (policy, pathway, p)
                    ],
                    key=_identity,
                )
                values = [row["mean_n_agents"] for row in group]
                values_here.extend(values)
                x = position + offset
                if values:
                    if len(values) > 1:
                        ax.boxplot(
                            [values],
                            positions=[x],
                            widths=0.22,
                            whis=1.5,
                            showfliers=False,
                            patch_artist=True,
                            manage_ticks=False,
                            boxprops=dict(facecolor=PATH_COLORS[pathway], alpha=0.2),
                            medianprops=dict(color=PATH_COLORS[pathway], linewidth=1.6),
                        )
                    jitter = np.linspace(-0.05, 0.05, len(values)) if len(values) > 1 else [0.0]
                    ax.scatter(x + np.asarray(jitter), values, s=10, alpha=0.45, color=PATH_COLORS[pathway], zorder=3)
                    means.append(float(np.mean(values)))
                    ax.scatter([x], [means[-1]], marker="D", s=21, color=PATH_COLORS[pathway], zorder=4)
                else:
                    means.append(np.nan)
                path_sizes.append(str(len(values)))
            ax.plot(np.arange(len(ps)) + offset, means, color=PATH_COLORS[pathway], lw=1)
            sizes.append(path_sizes)
        ax.set(
            xticks=range(len(ps)),
            xticklabels=[f"{p:g}" for p in ps],
            xlim=(-0.55, len(ps) - 0.45),
            xlabel="Repost probability p",
            title=policy,
        )
        table_axis = axes[1, column]
        table_axis.set_axis_off()
        table = table_axis.table(
            cellText=sizes,
            rowLabels=pathways,
            colLabels=[f"p={p:g}" for p in ps],
            loc="center",
            cellLoc="center",
            rowLoc="right",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.05)
        for index, pathway in enumerate(pathways, 1):
            table[index, -1].get_text().set_color(PATH_COLORS[pathway])
        if channel == "S":
            population = max((row["population"] for row in rows), default=1)
            ax.set_ylim(0, max(population, max(values_here, default=1)) * 1.05)
            ax.grid(axis="y", alpha=0.2)
        else:
            _positive_axis(ax, values_here)
    axes[0, 0].set_ylabel("Time-weighted mean " + CHANNEL_LABELS[channel] + " holders")
    handles = [Line2D([], [], color=PATH_COLORS[path], marker="D", markersize=4, label=path) for path in pathways]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=len(pathways), frameon=False)
    fig.suptitle("Definition v2 " + CHANNEL_LABELS[channel] + " | certified pathway distributions", fontsize=14)
    fig.text(
        0.5,
        0.025,
        "Boxes: Q1/median/Q3 across run means; whiskers: 1.5 IQR; all run dots; diamonds/lines: equal-run means. Tables: eligible run n.\n"
        "Completed-I_w groups; unmatched alpha/q and observation windows. Descriptive distributions, not causal or paired-p effects.\n"
        + (
            "S is physical support, not an automatically qualified bridge; full population scale shown."
            if channel == "S"
            else "Symlog retains measured zero; incomplete channel exposure and zero valid duration stay unavailable."
        ),
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.12, right=0.985, top=0.78, bottom=0.18, wspace=0.3, hspace=0.45)
    _save(fig, output, channel + "_pathway_mean_by_p", files)


def plot_time(channel, curves, policy, pathways, axis, estimator, ps, output, files):
    fig, axes = plt.subplots(len(pathways), 3, figsize=(13, 3.25 * len(pathways) + 0.6), squeeze=False)
    palette = ("#22618e", "#b45c23", "#2e7c67", "#8c5a9e", "#9e3f58")
    field = "mean_run_rate_per1000" if estimator == "equal-run" else "pooled_rate_per1000"
    for i, pathway in enumerate(pathways):
        for j, event in enumerate(EVENT_FIELDS):
            ax = axes[i, j]
            values = []
            for color, p in zip(palette, ps):
                selected = sorted(
                    [
                        row
                        for row in curves
                        if (row["channel"], row["policy"], row["pathway"], row["axis"], row["event"], row["p"])
                        == (channel, policy, pathway, axis, event, p)
                    ],
                    key=lambda row: row["bin"],
                )
                x = [
                    (row["bin_left"] + row["bin_right"]) / 2
                    if axis == "normalized_record" or row["bin_left"] == 0
                    else math.sqrt(row["bin_left"] * row["bin_right"])
                    for row in selected
                ]
                y = [row[field] if row[field] is not None else np.nan for row in selected]
                values.extend(value for value in y if math.isfinite(value))
                ax.plot(x, y, color=color, marker="o", markersize=2, linewidth=1.1, label=f"p={p:g}")
            title = {
                "formation": "First formation",
                "loss": "Support loss" if channel == "S" else "Qualification loss",
                "regeneration": "Regeneration",
            }[event]
            ax.set_title(pathway + " | " + title, fontsize=10)
            if axis == "native_time":
                ax.set_xscale("symlog", base=10, linthresh=1.0)
                ax.set_xlabel("Native completed round t")
            else:
                ax.set(xlim=(0, 1), xlabel="Record-normalized time t/T")
            _positive_axis(ax, values)
            if not values:
                ax.text(
                    0.5, 0.5, "NA: no positive exposure", transform=ax.transAxes, ha="center", fontsize=9, color=".4"
                )
    fig.supylabel("Events / 1,000 valid union-rounds", x=0.012, fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.947), ncol=max(1, len(ps)), frameon=False)
    fig.suptitle(
        CHANNEL_LABELS[channel] + " | " + policy + " | " + estimator + " | " + axis.replace("_", " "), fontsize=14
    )
    note = (
        "Count/exposure per run and bin, then equal-run mean over positive exposure."
        if estimator == "equal-run"
        else "Sensitivity: pooled counts / pooled exposure; longer exposed runs receive more weight."
    )
    fig.text(
        0.5,
        0.015,
        note
        + "\nWhole native rounds; T=source terminal. t/T changes x only. Initial stock, conversions and censor markers excluded.\n"
        "No exposure is NA; measured zero retained on symlog y (linear 0–1). Coverage: plot_tables.sqlite / time_coverage.\n"
        "Completed-I_w groups are descriptive; alpha/q mixtures vary by p and time.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0.035, 0.15, 1, 0.915))
    _save(fig, output, "_".join((channel, policy, axis, estimator, "events")), files)


def scan_tables(
    scan,
    *,
    channels=CHANNELS,
    native_bins=25,
    normalized_bins=20,
    plan_path=None,
    labels_path=None,
    label_receipt_path=None,
    matched_plan_path=None,
    matched_identity_receipt_path=None,
):
    """Read each selected aggregate collection once; no entity ledgers needed."""
    from ehk.bridges.store import Reader

    scan = Path(scan)
    manifest = read_json(scan / "scan_manifest.json")
    selected = manifest["selected"]
    joined, certification = certified_pathways(
        selected,
        plan_path=plan_path,
        labels_path=labels_path,
        label_receipt_path=label_receipt_path,
        matched_plan_path=matched_plan_path,
        matched_identity_receipt_path=matched_identity_receipt_path,
    )
    rows, collections, checks = [], {}, []
    for key, identity in sorted(joined.items()):
        directory = scan / "runs" / "__".join(key)
        with Reader(directory) as store:
            if identity["identity_match"] and store.source_max_step != identity["certified_source_terminal"]:
                raise ValueError("collected source terminal differs from certified trajectory")
            if store.metadata.get("sampled"):
                raise ValueError("these plots require dense observation, not sparse gap-censored input")
            for channel in channels:
                # Read the tiny closed-epoch summaries first to determine the
                # common bin layout. Do not retain every run's dense series.
                profile = Profile(
                    channel,
                    store.population,
                    store.source_max_step,
                    tuple(store.summaries(channel=channel, scope="union", side=None)),
                    (),
                )
                summary = profile.run_summary(identity)
                rows.append(summary)
            collections["__".join(key)] = dict(
                metadata_sha256=sha(directory / "metadata.json"), sqlite_sha256=sha(directory / "results.sqlite")
            )
    ps = sorted({row["p"] for row in joined.values()})
    pathways = tuple(
        path for path in ("PbS", "SbP", "Unknown") if any(row["pathway"] == path for row in joined.values())
    )
    policies = tuple(policy for policy in POLICIES if any(row["policy"] == policy for row in joined.values()))
    eligible = [row for row in rows if row["eligible"]]
    terminal_max = max((row["record_terminal_t"] for row in eligible), default=0)
    elapsed_edges = native_edges(terminal_max, native_bins)
    run_bins, bin_checks = [], []
    indexed = {(_identity(row), row["channel"]): row for row in rows}
    for key, identity in sorted(joined.items()):
        directory = scan / "runs" / "__".join(key)
        # The first pass certified these immutable completed files. A second
        # handle reads one run/channel at a time, with no run-long global cache.
        with Reader(directory, verify_files=False) as store:
            if sha(directory / "metadata.json") != collections["__".join(key)]["metadata_sha256"]:
                raise ValueError("collection metadata changed while preparing plots")
            if identity["p"] == 0 and "O" in channels and "P" in channels:
                for method in (store.summaries, store.series):
                    for a, b in zip_longest(
                        method(channel="O", scope="union", side=None), method(channel="P", scope="union", side=None)
                    ):
                        if (
                            a is None
                            or b is None
                            or {k: v for k, v in a.items() if k != "channel"}
                            != {k: v for k, v in b.items() if k != "channel"}
                        ):
                            raise ValueError("p=0 opinion/post aggregate negative control differs")
            for channel in channels:
                profile = Profile.from_store(store, channel)
                row = indexed[key, channel]
                checks.append(dict(dataset=key[0], run_id=key[1], channel=channel, **profile.validate()))
                if not row["eligible"]:
                    continue
                for axis, edges, normalized in (
                    ("native_time", elapsed_edges, False),
                    ("normalized_record", list(range(normalized_bins + 1)), True),
                ):
                    bins = profile.bins(edges, normalized=normalized)
                    for index, item in enumerate(bins):
                        for event, field in EVENT_FIELDS.items():
                            W, count = item["exposure_native_rounds"], item["n_events"][event]
                            run_bins.append(
                                dict(
                                    axis=axis,
                                    **{
                                        name: row[name]
                                        for name in (
                                            "dataset",
                                            "run_id",
                                            "channel",
                                            "policy",
                                            "pathway",
                                            "p",
                                            "alpha",
                                            "q",
                                        )
                                    },
                                    event=event,
                                    bin=index,
                                    bin_left=edges[index] / normalized_bins if normalized else edges[index],
                                    bin_right=edges[index + 1] / normalized_bins if normalized else edges[index + 1],
                                    exposure_native_rounds=W,
                                    n_events=count,
                                    n_uncertain=item["n_uncertain"][event],
                                    rate_per1000=ratio(count, W),
                                    risk_holder_rounds=item[
                                        {
                                            "formation": "never_seen_holder_rounds",
                                            "loss": "active_holder_rounds",
                                            "regeneration": "seen_inactive_holder_rounds",
                                        }[event]
                                    ],
                                    unknown_holder_rounds=item["unknown_holder_rounds"],
                                )
                            )
                    bin_checks.append(
                        dict(
                            dataset=row["dataset"],
                            run_id=row["run_id"],
                            channel=channel,
                            axis=axis,
                            native_union_rounds=row["observed_native_rounds"],
                            binned_union_rounds=sum(item["exposure_native_rounds"] for item in bins),
                            **{event: sum(item["n_events"][event] for item in bins) for event in EVENT_FIELDS},
                        )
                    )
    curves = aggregate_bins(run_bins)
    present = {
        tuple(row[field] for field in ("axis", "channel", "policy", "pathway", "p", "event", "bin")) for row in curves
    }
    for channel in channels:
        for policy in policies:
            for pathway in pathways:
                for p in ps:
                    for axis, edges, normalized in (
                        ("native_time", elapsed_edges, False),
                        ("normalized_record", list(range(normalized_bins + 1)), True),
                    ):
                        for index, (left, right) in enumerate(zip(edges, edges[1:])):
                            for event in EVENT_FIELDS:
                                key = axis, channel, policy, pathway, p, event, index
                                if key not in present:
                                    curves.append(
                                        dict(
                                            zip(("axis", "channel", "policy", "pathway", "p", "event", "bin"), key),
                                            bin_left=left / normalized_bins if normalized else left,
                                            bin_right=right / normalized_bins if normalized else right,
                                            n_contributing_runs=0,
                                            n_eligible_runs=0,
                                            exposure_native_rounds=0,
                                            n_events=0,
                                            n_uncertain=0,
                                            mean_run_rate_per1000=None,
                                            pooled_rate_per1000=None,
                                        )
                                    )
    curves.sort(
        key=lambda row: tuple(row[key] for key in ("axis", "channel", "policy", "pathway", "p", "event", "bin"))
    )
    coverage = [
        {
            key: value
            for key, value in row.items()
            if key not in ("event", "n_events", "n_uncertain", "mean_run_rate_per1000", "pooled_rate_per1000")
        }
        for row in curves
        if row["event"] == "formation"
    ]
    tables = dict(
        plot_runs=rows,
        count_distributions=distribution_table(rows, channels, policies, pathways, ps),
        time_runs=run_bins,
        time_bins=curves,
        time_coverage=coverage,
        time_checks=bin_checks,
        aggregate_checks=checks,
        pathway_join=list(joined.values()),
    )
    return tables, dict(
        certification=certification,
        collections=collections,
        ps=ps,
        pathways=pathways,
        policies=policies,
        channels=list(channels),
        selected_runs=len(joined),
    )


def render_scan(
    scan,
    output,
    *,
    channels=CHANNELS,
    native_bins=25,
    normalized_bins=20,
    rate="both",
    export_csv=False,
    plan_path=None,
    labels_path=None,
    label_receipt_path=None,
    matched_plan_path=None,
    matched_identity_receipt_path=None,
):
    if native_bins < 1 or normalized_bins < 1 or rate not in ("both", "equal-run", "pooled"):
        raise ValueError("invalid plotting bins or estimator")
    if not channels or any(channel not in CHANNELS for channel in channels) or len(set(channels)) != len(channels):
        raise ValueError("channels must be unique U/O/P/S values")
    scan = resolve_path(scan, base=Path.cwd())
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tables, context = scan_tables(
        scan,
        channels=channels,
        native_bins=native_bins,
        normalized_bins=normalized_bins,
        plan_path=plan_path,
        labels_path=labels_path,
        label_receipt_path=label_receipt_path,
        matched_plan_path=matched_plan_path,
        matched_identity_receipt_path=matched_identity_receipt_path,
    )
    write_tables(output / "plot_tables.sqlite", tables)
    if export_csv:
        for name, rows in tables.items():
            write_csv(output / (name + ".csv"), rows)
    files = []
    estimators = ("equal-run", "pooled") if rate == "both" else (rate,)
    for channel in channels:
        plot_boxes(
            channel,
            [row for row in tables["plot_runs"] if row["channel"] == channel],
            context["policies"],
            context["pathways"],
            context["ps"],
            output,
            files,
        )
        for policy in context["policies"]:
            for axis in ("native_time", "normalized_record"):
                for estimator in estimators:
                    plot_time(
                        channel,
                        tables["time_bins"],
                        policy,
                        context["pathways"],
                        axis,
                        estimator,
                        context["ps"],
                        output,
                        files,
                    )
    receipt = dict(
        status="rendered_pending_visual_QA",
        scan=portable_path(scan, base=output),
        path_schema=2,
        figures=len(files) // 2,
        files=files,
        channels=context["channels"],
        selected_runs=context["selected_runs"],
        pathways=context["pathways"],
        estimators=estimators,
        channel_coverage={
            channel: dict(Counter(row["plot_status"] for row in tables["plot_runs"] if row["channel"] == channel))
            for channel in channels
        },
        source_collections=context["collections"],
        pathway_certification=context["certification"],
        plot_tables_sha256=sha(output / "plot_tables.sqlite"),
        bin_conservation_checks=len(tables["time_checks"]),
        source_hashes={
            Path(__file__).name: sha(__file__),
            "ehk/bridges/statistics.py": sha(statistics.__file__),
            "ehk/bridges/store.py": sha(store.__file__),
        },
        count_unit="One time-weighted union mean per complete run; linear interpolated quantiles across run means",
        frequency_unit="Events per 1000 valid native union-rounds; equal-run and pooled estimators remain separate",
        normalized_x="Absolute native step / source terminal T; no compressed clock",
        unavailable="Uncollected products unavailable; no exposure NA; measured zero retained on symlog",
        raw_archive_inputs_read=False,
        full_source_scan=False,
    )
    atomic_json(output / "redraw_receipt.json", receipt, compact=True)
    return receipt
