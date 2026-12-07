"""One five-observable publication figure from authenticated analysis tables.

Only exported means and confidence limits are verified and displayed here.
No simulation, raw-record, database or estimation implementation is imported.
"""

from __future__ import annotations

import hashlib
import json
import math
from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

import common.plotting.core as plotting_core
import common.plotting.files as plotting_files
from common.io.atomic import atomic_path
from common.io.json import atomic_json, fingerprint, sha
from common.io.references import portable_path, resolve_path
from common.plotting import PAPER_WIDTH, setup_paper_params
from common.plotting.files import save_figure

POLICIES = ("StructureM9", "OpinionM9")
HISTORIES = (0, 2, 6)
POSTS = (0.0, 0.1, 0.25, 0.5)
BASE_METRICS = ("rewiring_events", "normalized_rewiring_time", "closed_triads")
ATTAINMENT_METRIC = "first_attainment_is_0p8"
ADDITIONAL_METRICS = ("mean_rewire_step", ATTAINMENT_METRIC)
METRICS = ("rewiring_events", "mean_rewire_step", "normalized_rewiring_time", ATTAINMENT_METRIC, "closed_triads")
COLORS = {"StructureM9": "#0072B2", "OpinionM9": "#D55E00"}
MARKERS = {0: "o", 2: "^", 6: "s"}
LINESTYLES = {0: "-", 2: (0, (4.0, 2.0)), 6: (0, (1.0, 1.8))}
RAW_DIVISORS = {
    "rewiring_events": 1e3,
    "normalized_rewiring_time": 1.0,
    "mean_rewire_step": 1.0,
    ATTAINMENT_METRIC: 1.0,
    "closed_triads": 1e4,
}
RAW_LABELS = {
    "rewiring_events": r"Rewiring events ($10^3$)",
    "normalized_rewiring_time": r"Mean event step / $t_a$",
    "mean_rewire_step": "Mean event step",
    ATTAINMENT_METRIC: r"Time to $I_s=0.8$ (steps)",
    "closed_triads": r"Closed triads ($10^4$)",
}
MEAN_FIELDS = ["policy", "kh", "p", "metric", "n_runs", "n_blocks", "mean", "population_std", "ci95_low", "ci95_high"]
STATISTIC = (
    "Means and 95% Student t confidence intervals across six independent seed-block means. "
    "Each block first averages the same 12 fixed alpha/q settings. There are 72 trajectories "
    "per policy/history/p condition, but only six independent blocks; parameter cells are not "
    "independent repeats. Confidence intervals are not population standard deviations and are "
    "not adjusted for multiple comparisons."
    " In panel (d), each block instead averages observed first attainments among terminal "
    "multiple-peak runs; eligible, reached and unreached counts are retained separately. "
    "A panel-(d) point is displayed only when all six blocks contain at least one eligible "
    "attainer; other conditions are left blank and connecting lines break at those positions."
)


def _digest_identity(receipt, filename):
    matches = []
    for section in ("files", "outputs"):
        identities = receipt.get(section, {})
        if not isinstance(identities, dict):
            continue
        for name, identity in identities.items():
            if str(name).replace("\\", "/") not in (filename, "tables/" + filename):
                continue
            digest = identity.get("sha256") if isinstance(identity, dict) else identity
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"Invalid analysis digest for {filename}")
            matches.append(digest.lower())
    if not matches or len(set(matches)) != 1:
        raise ValueError(f"Analysis receipt does not unambiguously authenticate {filename}")
    return matches[0]


def _validate_means(frame, metrics, label):
    missing = set(MEAN_FIELDS) - set(frame)
    if missing:
        raise ValueError(f"Missing {label} fields: {sorted(missing)}")
    numeric = sorted(set(MEAN_FIELDS) - {"policy", "metric"})
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    incomplete = frame.metric.eq(ATTAINMENT_METRIC) & frame.n_blocks.lt(6)
    identity_fields = ["kh", "p", "n_runs", "n_blocks"]
    if (not np.isfinite(frame[identity_fields].to_numpy(dtype=float)).all()
            or not frame.n_blocks.between(0, 6).all()
            or not frame.n_blocks.eq(np.floor(frame.n_blocks)).all()
            or not frame.loc[~frame.metric.eq(ATTAINMENT_METRIC), "n_blocks"].eq(6).all()):
        raise ValueError("Require six populated independent blocks outside panel d and integer n_blocks in [0,6]")
    if (np.isinf(frame[numeric].to_numpy(dtype=float)).any()
            or not np.isfinite(frame.loc[~incomplete, numeric].to_numpy(dtype=float)).all()):
        raise ValueError(f"Nonfinite {label} observations or confidence limits")
    if not frame.n_runs.eq(72).all() or (frame.population_std < 0).any():
        raise ValueError("Require 72 trajectories per condition and nonnegative population SD")
    displayed = frame.loc[~incomplete]
    tolerance = np.maximum(1.0, np.abs(displayed["mean"].to_numpy(dtype=float))) * 1e-11
    if ((displayed.ci95_low - displayed["mean"] > tolerance)
            | (displayed["mean"] - displayed.ci95_high > tolerance)).any():
        raise ValueError(f"A {label} confidence interval does not contain its estimate")
    keys = ["policy", "kh", "p", "metric"]
    expected = {(policy, kh, p, metric) for policy in POLICIES for kh in HISTORIES for p in POSTS for metric in metrics}
    if frame.duplicated(keys).any() or set(map(tuple, frame[keys].to_numpy())) != expected:
        raise ValueError(f"The {label} table is not the complete two-policy/three-history/four-p metric grid")
    attainment = frame[frame.metric == ATTAINMENT_METRIC]
    if len(attainment):
        counts = ["n_eligible", "n_reached", "n_unreached", "n_excluded"]
        if not set(counts).issubset(frame):
            raise ValueError("Panel d requires attainment counts; rerun history analyze from study.sqlite")
        values = attainment[counts].apply(pd.to_numeric, errors="raise")
        if (not np.isfinite(values.to_numpy()).all() or (values < 0).any().any()
                or not np.equal(values, np.floor(values)).all().all()
                or not (values.n_reached + values.n_unreached).eq(values.n_eligible).all()
                or not (values.n_eligible + values.n_excluded).eq(attainment.n_runs).all()
                or not values.n_reached.ge(attainment.n_blocks).all()
                or not values.n_reached.le(12 * attainment.n_blocks).all()):
            raise ValueError("Invalid panel-d eligible/reached/unreached counts")


def _read_tables(directory):
    directory = resolve_path(directory, base=Path.cwd())
    receipt_path = directory / "analysis_receipt.json"
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    if receipt.get("schema", 0) < 3 or receipt.get("attainment", {}).get("metric") != ATTAINMENT_METRIC:
        raise ValueError("Retired AUC panel-d analysis cannot supply first-attainment times; "
                         "rerun history analyze --study DATASET --output ANALYSIS from study.sqlite")
    frames, identities = {}, {}
    for name, metrics in (("means.csv", BASE_METRICS), ("means_additional.csv", ADDITIONAL_METRICS)):
        path = directory / name
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != _digest_identity(receipt, name):
            raise ValueError(f"Analysis table changed after its authenticated export: {path}")
        frame = pd.read_csv(BytesIO(raw))
        _validate_means(frame, metrics, name)
        frames[name] = frame
        identities[name] = dict(path=path.name, path_base="analysis", sha256=digest, bytes=len(raw))
    identities["analysis_receipt.json"] = dict(
        path=receipt_path.name,
        path_base="analysis",
        sha256=hashlib.sha256(receipt_bytes).hexdigest(),
        bytes=len(receipt_bytes),
    )
    return frames, identities, receipt


def _records(frame):
    ordered = frame.sort_values(["policy", "kh", "p", "metric"])[MEAN_FIELDS]
    return ordered.astype(object).where(pd.notna(ordered), None).to_dict("records")


def _attainment_coverage(means):
    frame = means[means.metric.eq(ATTAINMENT_METRIC)]
    fields = ["policy", "kh", "p", "n_blocks", "n_eligible", "n_reached", "n_unreached", "n_excluded"]
    return dict(
        required_blocks=6,
        total_conditions=len(frame),
        displayed_conditions=int(frame.n_blocks.eq(6).sum()),
        omitted_conditions=frame.loc[frame.n_blocks.lt(6), fields].sort_values(["policy", "kh", "p"]).to_dict("records"),
        omission_rule="n_blocks < 6: no point or interval; connecting lines break",
    )


def _caption(time_scale, attainment_scale, coverage=None):
    scale_note = (
        "a logarithmic axis because every displayed confidence limit is positive. "
        if time_scale == "log"
        else "a symmetric-log axis because at least one confidence limit is nonpositive; all limits, including negative ones, are retained. "
    )
    omitted_note = ""
    if coverage and coverage["omitted_conditions"]:
        conditions = "; ".join(
            f"{row['policy']} kh={row['kh']}, p={row['p']:g} "
            f"({row['n_blocks']}/6 populated blocks; eligible={row['n_eligible']}, "
            f"reached={row['n_reached']}, unreached={row['n_unreached']}, excluded={row['n_excluded']})"
            for row in coverage["omitted_conditions"]
        )
        omitted_note = f" Panel (d) omits {len(coverage['omitted_conditions'])} of {coverage['total_conditions']} conditions: {conditions}."
    return (
        "History retention and reposting under StructureM9 and OpinionM9 recommendation. "
        "Panels show (a) successful rewiring-event count, (b) absolute mean rewiring-event step, "
        "(c) mean rewiring-event step divided by the run's activity time, (d) first sampled "
        "attainment of local homogeneity I_s=0.8 among terminal multiple-peak runs, and (e) terminal directed transitive closed-triad "
        "count. Normalized event time is a relative measure and need not imply earlier absolute "
        "rewiring; panel (b) displays its absolute counterpart. Policy is encoded by color and "
        "retained-post count kh=0,2,6 by marker and line style. The categorical p values "
        "0,0.1,0.25,0.5 are equally spaced. Small fixed horizontal offsets separate overlapping "
        "intervals; connecting lines guide the eye. Points are means and error bars are 95% "
        "confidence intervals. Panel (b) uses "
        + scale_note
        + f"Panel (d) uses a {attainment_scale} axis and raw simulation steps; its first-attainment "
        "times are linearly interpolated between saved adaptive samples. Unreached runs are not "
        "assigned terminal-step times. Panels (a,c,e) use linear vertical axes. Axis multipliers rescale original units only. "
        "The source study contains all 1,728 trajectories across the 12 fixed preselected (alpha,q) settings, "
        "four repost probabilities, three history lengths and two policies. Each of six independent "
        "seed blocks shares its physical initial state across treatments. "
        + STATISTIC
        + omitted_note
        + " No grouping or filtering uses the post-treatment pathway index. The grid was selected "
        "using earlier StructureM9 SbP-like outcomes and the completed pilot was adopted after "
        "results were available. Estimates concern this selected grid and finite observation "
        "horizons, including capped trajectories; they do not estimate a general parameter-population "
        "or asymptotic effect.\n"
    )


def _axis_record(ax, *, metric, position, lines, scale_decision):
    divisor = RAW_DIVISORS[metric]
    limits = [float(value) for value in ax.get_ylim()]
    return dict(
        metric=metric,
        panel=chr(97 + position),
        row=position // 3,
        column=position % 3,
        display_divisor=float(divisor),
        xlabel=ax.get_xlabel(),
        ylabel=ax.get_ylabel(),
        xscale=ax.get_xscale(),
        yscale=ax.get_yscale(),
        xlim=[float(value) for value in ax.get_xlim()],
        ylim=limits,
        raw_ylim=[float(value * divisor) for value in limits],
        xticks=[float(value) for value in ax.get_xticks()],
        yticks=[float(value) for value in ax.get_yticks()],
        xticklabels=[label.get_text() for label in ax.get_xticklabels()],
        yticklabels=[label.get_text() for label in ax.get_yticklabels()],
        position=[float(value) for value in ax.get_position().bounds],
        scale_decision=scale_decision,
        lines=lines,
    )


def _vertical_scale(ax, metric, endpoints):
    if not endpoints:
        ax.set_ylim(0, 1)
        return dict(rule="no complete six-block conditions to display", scale="linear")
    low, high = min(endpoints), max(endpoints)
    if metric not in ("mean_rewire_step", ATTAINMENT_METRIC):
        span = max(high - low, abs(high) * 0.05, 0.001)
        ax.set_ylim(low - 0.1 * span, high + 0.1 * span)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        return dict(rule="linear original units; every confidence limit retained", scale="linear")
    if low > 0:
        ax.set_yscale("log")
        span = max(math.log(high) - math.log(low), 0.25)
        ax.set_ylim(math.exp(math.log(low) - 0.08 * span), math.exp(math.log(high) + 0.08 * span))
        return dict(rule="log if all displayed confidence intervals have positive lower limits", scale="log", base=10)
    maximum = max(abs(low), abs(high))
    linthresh = max(1.0, 10.0 ** (math.floor(math.log10(maximum)) - 2)) if maximum else 1.0
    ax.set_yscale("symlog", linthresh=linthresh, base=10)
    transform = ax.yaxis.get_transform()
    transformed = transform.transform(np.array([low, high]))
    padding = max(float(transformed[1] - transformed[0]), linthresh) * 0.08
    ax.set_ylim(*transform.inverted().transform(transformed + np.array([-padding, padding])))
    return dict(
        rule="symlog if any confidence lower limit is nonpositive; no clipping",
        scale="symlog",
        base=10,
        linthresh=float(linthresh),
    )


def _raw_means(means, stem, numerical_sha, root):
    setup_paper_params()
    plt.rcParams.update(
        {
            "font.size": 13.5,
            "axes.labelsize": 13.5,
            "axes.titlesize": 13.5,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 12,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(PAPER_WIDTH * 11 / 12, 5.0))
    panel_lines, scale_decisions = [], []
    coverage = _attainment_coverage(means)
    positions = np.arange(len(POSTS), dtype=float)
    for position, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
        divisor = RAW_DIVISORS[metric]
        endpoints, lines = [], []
        for policy_index, policy in enumerate(POLICIES):
            for history_index, kh in enumerate(HISTORIES):
                block = means[(means.policy == policy) & (means.kh == kh) & (means.metric == metric)].sort_values("p")
                values = block["mean"].to_numpy(dtype=float) / divisor
                low = block.ci95_low.to_numpy(dtype=float) / divisor
                high = block.ci95_high.to_numpy(dtype=float) / divisor
                displayed = block.n_blocks.eq(6).to_numpy()
                values[~displayed] = low[~displayed] = high[~displayed] = np.nan
                endpoints.extend(low[displayed].tolist() + high[displayed].tolist())
                shift = (history_index - 1) * 0.055 + (policy_index - 0.5) * 0.025
                x = positions + shift
                ax.errorbar(
                    x,
                    values,
                    yerr=np.maximum(0, np.vstack((values - low, high - values))),
                    color=COLORS[policy],
                    marker=MARKERS[kh],
                    linestyle=LINESTYLES[kh],
                    linewidth=1.3,
                    markersize=4.6,
                    markeredgewidth=0.7,
                    capsize=2.2,
                    elinewidth=0.85,
                    capthick=0.85,
                    alpha=0.95,
                    zorder=3 + history_index,
                )
                lines.append(
                    dict(
                        policy=policy,
                        kh=kh,
                        p=block.p.to_list(),
                        base_x=positions.tolist(),
                        x=x.tolist(),
                        mean=[float(v * divisor) if show else None for v, show in zip(values, displayed)],
                        ci95_low=[float(v * divisor) if show else None for v, show in zip(low, displayed)],
                        ci95_high=[float(v * divisor) if show else None for v, show in zip(high, displayed)],
                        display_mean=[float(v) if show else None for v, show in zip(values, displayed)],
                        display_ci95_low=[float(v) if show else None for v, show in zip(low, displayed)],
                        display_ci95_high=[float(v) if show else None for v, show in zip(high, displayed)],
                        displayed=displayed.tolist(),
                        color=COLORS[policy],
                        marker=MARKERS[kh],
                        linestyle=LINESTYLES[kh],
                        **({name: block[name].to_list() for name in
                            ("n_runs", "n_blocks", "n_eligible", "n_reached", "n_unreached", "n_excluded")}
                           if metric == ATTAINMENT_METRIC else {}),
                    )
                )
        scale_decisions.append(_vertical_scale(ax, metric, endpoints))
        panel_lines.append(lines)
        ax.set_xlim(-0.24, 3.24)
        ax.set_xticks(positions, [f"{p:g}" for p in POSTS])
        ax.set_xlabel(r"Repost probability $p$" if position >= 3 else "", labelpad=3)
        ax.set_ylabel(RAW_LABELS[metric], labelpad=3)
        ax.set_title(f"({chr(97 + position)})", loc="left", pad=3)
        if metric in ("rewiring_events", "closed_triads"):
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.grid(axis="y", alpha=0.22, ls="--", linewidth=0.7)
        ax.set_axisbelow(True)
    legend_ax = axes[1, 2]
    legend_ax.set_axis_off()
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[policy],
            marker=MARKERS[kh],
            linestyle=LINESTYLES[kh],
            lw=1.4,
            ms=4.8,
            label=rf"{policy}, $k_h={kh}$",
        )
        for policy in POLICIES
        for kh in HISTORIES
    ]
    legend_ax.legend(handles=handles, loc="center", frameon=False, handlelength=2.5, labelspacing=0.35, borderaxespad=0)
    fig.tight_layout(pad=0.55, h_pad=0.75, w_pad=1.25)
    fig.set_dpi(300)
    fig.canvas.draw()
    panels = [
        _axis_record(ax, metric=metric, position=i, lines=panel_lines[i], scale_decision=scale_decisions[i])
        for i, (ax, metric) in enumerate(zip(axes.flat, METRICS))
    ]
    info = dict(
        layout="five-metric-raw-means",
        grid=[2, 3],
        metric_panels=5,
        legend_cell=[1, 2],
        numerical_sha256=numerical_sha,
        statistic=STATISTIC,
        source_rows=len(means),
        plotted_rows=len(means) - len(coverage["omitted_conditions"]),
        attainment_coverage=coverage,
        figure_size_inches=[float(value) for value in fig.get_size_inches()],
        tight_bbox_inches=[float(value) for value in fig.get_tightbbox(fig.canvas.get_renderer()).bounds],
        panels=panels,
        horizontal_offsets="(history_index-1)*0.055 + (policy_index-0.5)*0.025; categorical slot units",
        categorical_p_positions=dict(zip((f"{p:g}" for p in POSTS), positions.tolist())),
        legend=dict(
            position=[float(value) for value in legend_ax.get_position().bounds],
            labels=[handle.get_label() for handle in handles],
        ),
        files={},
    )
    for suffix in ("pdf", "png"):
        path = Path(str(stem) + "." + suffix)
        save_figure(
            fig, path, dpi=300, bbox_inches="tight", metadata={"Creator": "EHK history/reposting figure renderer"}
        )
        info["files"][suffix] = dict(path=path.relative_to(root).as_posix(), sha256=sha(path))
    caption = stem.with_name(stem.name + "_caption.txt")
    with atomic_path(caption) as temporary:
        temporary.write_text(_caption(scale_decisions[1]["scale"], scale_decisions[3]["scale"], coverage), encoding="utf-8")
    info["files"]["caption"] = dict(path=caption.relative_to(root).as_posix(), sha256=sha(caption))
    plt.close(fig)
    return info


def plot(tables: Path, output: Path):
    """Render one five-panel raw-mean figure from two authenticated mean tables."""
    tables = resolve_path(tables, base=Path.cwd())
    frames, source_files, source_receipt = _read_tables(tables)
    output = Path(output).expanduser().resolve()
    if output == Path(tables).expanduser().resolve():
        raise ValueError("Figure output must be separate from authenticated analysis tables")
    output.mkdir(parents=True, exist_ok=True)
    means = pd.concat(list(frames.values()), ignore_index=True)
    numerical = {name.removesuffix(".csv"): fingerprint(_records(frame)) for name, frame in frames.items()}
    numerical["plotted_means"] = fingerprint(_records(means))
    figure = _raw_means(means, output / "history_reposting", numerical["plotted_means"], output)
    receipt = dict(
        schema=2,
        renderer="history-reposting-raw-means-v4-first-attainment-coverage",
        code_sha256=sha(Path(__file__)),
        plotting_sources_sha256={
            module.__name__: sha(Path(module.__file__)) for module in (plotting_core, plotting_files)
        },
        source_files=source_files,
        source_analysis=portable_path(tables, base=output),
        source_path_base="manifest",
        source_analysis_schema=source_receipt.get("schema"),
        design=dict(
            policies=list(POLICIES),
            histories=list(HISTORIES),
            repost_probabilities=list(POSTS),
            selected_alpha_q_settings=12,
            independent_seed_blocks=6,
            trajectories_per_condition=72,
            total_trajectories=1728,
            mean_rows=len(frames["means.csv"]),
            additional_mean_rows=len(frames["means_additional.csv"]),
            metric_count=len(METRICS),
        ),
        statistic=STATISTIC,
        numerical_sha256=numerical,
        figure=figure,
        selected="raw_means",
        selected_files=figure["files"],
        files={identity["path"]: identity["sha256"] for identity in figure["files"].values()},
        versions=dict(matplotlib=matplotlib.__version__, numpy=np.__version__, pandas=pd.__version__),
    )
    atomic_json(output / "plot_receipt.json", receipt)
    return receipt
