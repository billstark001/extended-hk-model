"""Parameter-matched p comparisons using selected aggregate bridge histories."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from common.io.json import atomic_json, read_json, sha
from common.io.tables import write_csv
from common.storage.tables import write_tables
from ehk.bridges.statistics import CHANNELS, Profile
from experiments.paper.reposting.natural_evolution.fixed_subset.plots import (
    CHANNEL_LABELS,
    PATH_COLORS,
    _save,
    certified_pathways,
    np,
    plt,
)

METRICS = (
    "mean_count",
    "formations_per1000_rounds",
    "losses_per1000_rounds",
    "regenerations_per1000_rounds",
    "formations_conditional_per1000",
    "losses_conditional_per1000",
    "regenerations_conditional_per1000",
)
MATCH_FIELDS = ("dataset", "alpha", "q", "policy", "replicate", "history")


def common_window(low, high, cap, method):
    """Preserve first-epoch origins, including a zero-duration first epoch."""
    if not low or not high:
        return None
    if method == "epoch_relative_common":
        left, right = low["start"], high["start"]
        duration = min(cap, low["end"] - left, high["end"] - right)
    elif method == "absolute_overlap":
        left = right = max(low["start"], high["start"])
        duration = min(cap, low["end"] - left, high["end"] - right)
    else:
        raise ValueError("unknown alignment method")
    return (left, right, duration) if duration > 0 else None


def controlled_tables(
    scan,
    *,
    channels=CHANNELS,
    caps=(64, 256, 1024),
    methods=("epoch_relative_common", "absolute_overlap"),
    plan_path=None,
    labels_path=None,
    label_receipt_path=None,
    matched_plan_path=None,
    matched_identity_receipt_path=None,
):
    """Compare p=0 against each observed p at fixed alpha/q/policy/replicate."""
    from ehk.bridges.store import Reader

    caps = tuple(caps)
    if not channels or any(channel not in CHANNELS for channel in channels) or len(set(channels)) != len(channels):
        raise ValueError("channels must be unique U/O/P/S values")
    if not caps or any(type(cap) is not int or cap <= 0 for cap in caps):
        raise ValueError("window caps must be positive integers")
    if len(set(caps)) != len(caps) or not methods or len(set(methods)) != len(methods):
        raise ValueError("window caps and methods must be unique")
    if any(method not in ("epoch_relative_common", "absolute_overlap") for method in methods):
        raise ValueError("unknown alignment method")
    scan = Path(scan)
    manifest = read_json(scan / "scan_manifest.json")
    identities, certification = certified_pathways(
        manifest["selected"],
        plan_path=plan_path,
        labels_path=labels_path,
        label_receipt_path=label_receipt_path,
        matched_plan_path=matched_plan_path,
        matched_identity_receipt_path=matched_identity_receipt_path,
    )
    groups = defaultdict(dict)
    first, hashes = {}, {}
    for key, identity in identities.items():
        group = tuple(identity[field] for field in MATCH_FIELDS)
        if identity["p"] in groups[group]:
            raise ValueError("duplicate p within one fixed parameter/replicate cell")
        groups[group][identity["p"]] = identity
        directory = scan / "runs" / "__".join(key)
        with Reader(directory) as store:
            summaries = list(store.summaries(channel="U", scope="union", side=None))
            first[key] = min(summaries, key=lambda row: (row["start"], row["epoch"])) if summaries else None
            hashes["__".join(key)] = sha(directory / "metadata.json")
    windows, pairs, coverage = [], [], []
    for group, runs in sorted(groups.items()):
        baseline = runs.get(0.0)
        for p, high in sorted(runs.items()):
            if p == 0:
                continue
            meta = dict(zip(MATCH_FIELDS, group), target_p=p)
            low_key = (baseline["dataset"], baseline["run_id"]) if baseline else None
            high_key = high["dataset"], high["run_id"]
            reason = (
                "missing_p0"
                if baseline is None
                else "unknown_pathway"
                if "Unknown" in (baseline["pathway"], high["pathway"])
                else "pathway_changed"
                if baseline["pathway"] != high["pathway"]
                else None
            )
            requested = []
            for method in methods:
                for cap in caps:
                    alignment = common_window(first[low_key], first[high_key], cap, method) if reason is None else None
                    if alignment is None:
                        coverage.append(
                            dict(
                                meta,
                                method=method,
                                cap=cap,
                                included=False,
                                reason=reason or "no_positive_common_first_epoch",
                            )
                        )
                        continue
                    a0, a1, duration = alignment
                    coverage.append(
                        dict(
                            meta,
                            pathway=baseline["pathway"],
                            method=method,
                            cap=cap,
                            included=True,
                            reason="included",
                            window_rounds=duration,
                            full_cap=duration == cap,
                        )
                    )
                    requested.append((method, cap, a0, a1, duration))
            if not requested:
                continue
            # Decode each pair/channel once, then reuse its original history
            # for every cap and alignment. No global dense-history cache.
            with (
                Reader(scan / "runs" / "__".join(low_key), verify_files=False) as low_store,
                Reader(scan / "runs" / "__".join(high_key), verify_files=False) as high_store,
            ):
                for key, store in ((low_key, low_store), (high_key, high_store)):
                    if sha(store.directory / "metadata.json") != hashes["__".join(key)]:
                        raise ValueError("collection changed during controlled comparison")
                for channel in channels:
                    low_profile = Profile.from_store(low_store, channel, epoch=first[low_key]["epoch"])
                    high_profile = Profile.from_store(high_store, channel, epoch=first[high_key]["epoch"])
                    low_windows, high_windows = {}, {}
                    for method, cap, a0, a1, duration in requested:
                        if (a0, duration) not in low_windows:
                            low_windows[a0, duration] = low_profile.window(a0, a0 + duration)
                        if (a1, duration) not in high_windows:
                            high_windows[a1, duration] = high_profile.window(a1, a1 + duration)
                        low, high_window = low_windows[a0, duration], high_windows[a1, duration]
                        for identity, value in ((baseline, low), (high, high_window)):
                            windows.append(
                                dict(
                                    meta,
                                    pathway=baseline["pathway"],
                                    method=method,
                                    cap=cap,
                                    channel=channel,
                                    run_id=identity["run_id"],
                                    p=identity["p"],
                                    **value,
                                )
                            )
                        for metric in METRICS:
                            x, y = low[metric], high_window[metric]
                            pairs.append(
                                dict(
                                    meta,
                                    pathway=baseline["pathway"],
                                    method=method,
                                    cap=cap,
                                    channel=channel,
                                    window_rounds=duration,
                                    p0_run=baseline["run_id"],
                                    target_run=high["run_id"],
                                    metric=metric,
                                    p0=x,
                                    target=y,
                                    delta=y - x if x is not None and y is not None else None,
                                )
                            )
    grouped = defaultdict(list)
    cell_fields = ("dataset", "alpha", "q", "policy", "pathway", "channel", "target_p", "method", "cap", "metric")
    for row in pairs:
        grouped[tuple(row[key] for key in cell_fields)].append(row)
    cells = []
    for key, rows in sorted(grouped.items()):
        defined = [row for row in rows if row["delta"] is not None]
        cells.append(
            dict(
                zip(cell_fields, key),
                replicates=len(rows),
                defined_pairs=len(defined),
                p0=sum(row["p0"] for row in defined) / len(defined) if defined else None,
                target=sum(row["target"] for row in defined) / len(defined) if defined else None,
                delta=sum(row["delta"] for row in defined) / len(defined) if defined else None,
                min_window=min(row["window_rounds"] for row in rows),
                max_window=max(row["window_rounds"] for row in rows),
            )
        )
    return dict(controlled_windows=windows, paired_deltas=pairs, cell_effects=cells, coverage=coverage), dict(
        certification=certification,
        input_metadata_sha256=hashes,
        caps=caps,
        methods=methods,
        matching=MATCH_FIELDS,
        pathway_rule="Both p endpoints must have the same authenticated pathway",
        first_epoch="Earliest union epoch by start then epoch number, including zero-duration epochs",
        limitation="p0 reused across target contrasts; post-hoc pathway conditioning; no independent-event or causal inference",
    )


def render_controlled(
    scan,
    output,
    *,
    channels=CHANNELS,
    caps=(64, 256, 1024),
    methods=("epoch_relative_common", "absolute_overlap"),
    export_csv=False,
    plan_path=None,
    labels_path=None,
    label_receipt_path=None,
    matched_plan_path=None,
    matched_identity_receipt_path=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tables, context = controlled_tables(
        scan,
        channels=channels,
        caps=caps,
        methods=methods,
        plan_path=plan_path,
        labels_path=labels_path,
        label_receipt_path=label_receipt_path,
        matched_plan_path=matched_plan_path,
        matched_identity_receipt_path=matched_identity_receipt_path,
    )
    write_tables(output / "controlled_tables.sqlite", tables)
    if export_csv:
        for name, rows in tables.items():
            write_csv(output / (name + ".csv"), rows)
    files = []
    cells = tables["cell_effects"]
    metrics = METRICS[:4]
    for channel in channels:
        for method in methods:
            fig, axes = plt.subplots(2, 4, figsize=(15, 7), squeeze=False)
            for policy_index, policy in enumerate(("OpinionM9", "StructureM9")):
                for metric_index, metric in enumerate(metrics):
                    ax = axes[policy_index, metric_index]
                    ax.axhline(0, color=".6", lw=0.7)
                    # The largest cap is the primary displayed window. All
                    # caps and exact common durations remain in SQLite.
                    for pathway, offset in (("PbS", -0.012), ("SbP", 0.012)):
                        group = [
                            row
                            for row in cells
                            if (row["channel"], row["method"], row["policy"], row["metric"], row["pathway"], row["cap"])
                            == (channel, method, policy, metric, pathway, max(caps))
                            and row["delta"] is not None
                        ]
                        ps = sorted({row["target_p"] for row in group})
                        means = []
                        for p in ps:
                            values = [row["delta"] for row in group if row["target_p"] == p]
                            jitter = np.linspace(-0.006, 0.006, len(values)) if len(values) > 1 else [0.0]
                            ax.scatter(
                                p + offset + np.asarray(jitter), values, s=12, alpha=0.45, color=PATH_COLORS[pathway]
                            )
                            means.append(sum(values) / len(values))
                        ax.plot(
                            np.asarray(ps) + offset,
                            means,
                            color=PATH_COLORS[pathway],
                            marker="D",
                            markersize=4,
                            label=pathway,
                        )
                    ax.set_yscale("symlog", base=10, linthresh=1.0)
                    ax.grid(alpha=0.15)
                    ax.set_xlabel("Target p (contrast to p=0)")
                    ax.set_title(policy + " | " + metric.replace("_per1000_rounds", "").replace("_", " "), fontsize=9)
                    if metric_index == 0:
                        ax.set_ylabel("Delta holders" if metric == "mean_count" else "Delta events / 1,000 rounds")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.947), ncol=2, frameon=False)
            fig.suptitle(CHANNEL_LABELS[channel] + " | fixed alpha/q/policy/replicate | " + method.replace("_", " "))
            fig.text(
                0.5,
                0.015,
                f"Dots: matched cells; diamonds/lines: equal-cell means. Display cap={max(caps)}; exact shared durations may be shorter.\n"
                "Columns: mean holders, then formation/loss/regeneration events per 1,000 valid native union-rounds.\n"
                "Both endpoints retain the same authenticated completed-I_w pathway. Original epoch seen histories and known-risk exposures retained.\n"
                "p=0 reused across target contrasts; small selected sample and post-hoc grouping do not identify a causal p/pathway effect.",
                ha="center",
                fontsize=8,
            )
            fig.tight_layout(rect=(0.02, 0.14, 1, 0.91))
            _save(fig, output, channel + "_controlled_" + method, files)
    receipt = dict(
        status="rendered_pending_visual_QA",
        context=context,
        files=files,
        figures=len(files) // 2,
        tables_sha256=sha(output / "controlled_tables.sqlite"),
        table_rows={name: len(rows) for name, rows in tables.items()},
        source_sha256=sha(__file__),
        raw_archive_inputs_read=False,
        full_source_scan=False,
    )
    atomic_json(output / "controlled_receipt.json", receipt, compact=True)
    return receipt
