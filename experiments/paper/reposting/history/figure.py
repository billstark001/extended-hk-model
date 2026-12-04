"""Publication candidates from authenticated history/reposting analysis tables.

This reader deliberately does not import simulation, database or estimation
code. Means and confidence intervals are evaluated by the analysis owner; this
module verifies, displays and authenticates their exported values.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from io import BytesIO
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

import common.plotting.core as plotting_core
import common.plotting.files as plotting_files
from common.io.atomic import atomic_path
from common.io.json import atomic_json, fingerprint, sha
from common.plotting import PAPER_WIDTH, setup_paper_params
from common.plotting.files import save_figure

POLICIES = ("StructureM9", "OpinionM9")
HISTORIES = (0, 2, 6)
POSTS = (0.0, 0.1, 0.25, 0.5)
LAYOUTS = ("rawline", "groupedbar", "pairedheatmap")
METRICS = ("rewiring_events", "normalized_rewiring_time", "subjective_index_auc", "closed_triads")
COLORS = {"StructureM9": "#0072B2", "OpinionM9": "#D55E00"}
POLICY_LABELS = {"StructureM9": "StructureM9", "OpinionM9": "OpinionM9"}
MARKERS = {0: "o", 2: "^", 6: "s"}
LINESTYLES = {0: "-", 2: (0, (4.0, 2.0)), 6: (0, (1.0, 1.8))}
RAW_DIVISORS = {
    "rewiring_events": 1e3,
    "normalized_rewiring_time": 1.0,
    "subjective_index_auc": 1.0,
    "closed_triads": 1e4,
}
RAW_LABELS = {
    "rewiring_events": r"#rewiring events ($10^3$)",
    "normalized_rewiring_time": "Norm. occurrence time",
    "subjective_index_auc": r"AUC of $I_s$",
    "closed_triads": r"#closed triads ($10^4$)",
}
HEAT_DIVISORS = {
    "rewiring_events": 1e2,
    "normalized_rewiring_time": 1e-2,
    "subjective_index_auc": 1e-2,
    "closed_triads": 1e3,
}
HEAT_LABELS = {
    "rewiring_events": r"$\Delta$ #rewiring events ($10^2$)",
    "normalized_rewiring_time": r"$\Delta$ norm. occurrence time ($10^{-2}$)",
    "subjective_index_auc": r"$\Delta$ AUC of $I_s$ ($10^{-2}$)",
    "closed_triads": r"$\Delta$ #closed triads ($10^3$)",
}
STATISTIC = (
    "Means and 95% Student t confidence intervals across six independent seed-block "
    "means. Each block first averages the same 12 fixed alpha/q settings. Policy "
    "contrasts are OpinionM9 minus StructureM9, paired within each setting and seed "
    "block before averaging. There are 72 trajectories per policy/history/p condition, "
    "but only six independent blocks; parameter cells are not independent repeats. "
    "Confidence intervals are not population standard deviations and are not adjusted "
    "for multiple comparisons."
)


def _digest_identity(receipt, filename):
    """Read either common analysis-receipt spelling without guessing a digest."""
    matches = []
    for section in ("files", "outputs"):
        identities = receipt.get(section, {})
        if not isinstance(identities, dict):
            continue
        for name, identity in identities.items():
            normalized = str(name).replace("\\", "/")
            if normalized not in (filename, "tables/" + filename):
                continue
            digest = identity.get("sha256") if isinstance(identity, dict) else identity
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"Invalid analysis digest for {filename}")
            matches.append(digest.lower())
    if not matches or len(set(matches)) != 1:
        raise ValueError(f"Analysis receipt does not unambiguously authenticate {filename}")
    return matches[0]


def _read_tables(directory):
    directory = Path(directory).expanduser().resolve()
    receipt_path = directory / "analysis_receipt.json"
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    frames, identities = {}, {}
    for name in ("means.csv", "policy_contrasts.csv"):
        path = directory / name
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != _digest_identity(receipt, name):
            raise ValueError(f"Analysis table changed after its authenticated export: {path}")
        frames[name] = pd.read_csv(BytesIO(raw))
        identities[name] = dict(path=str(path), sha256=digest, bytes=len(raw))
    means, contrasts = frames["means.csv"], frames["policy_contrasts.csv"]
    _validate_tables(means, contrasts)
    identities["analysis_receipt.json"] = dict(
        path=str(receipt_path), sha256=hashlib.sha256(receipt_bytes).hexdigest(), bytes=len(receipt_bytes)
    )
    return means, contrasts, identities, receipt


def _validate_tables(means, contrasts):
    mean_fields = {
        "policy",
        "kh",
        "p",
        "metric",
        "n_runs",
        "n_blocks",
        "mean",
        "population_std",
        "ci95_low",
        "ci95_high",
    }
    contrast_fields = {"kh", "p", "metric", "mean_difference", "ci95_low", "ci95_high", "n_blocks"}
    for frame, fields, label in ((means, mean_fields, "means"), (contrasts, contrast_fields, "contrasts")):
        if fields - set(frame):
            raise ValueError(f"Missing {label} fields: {sorted(fields - set(frame))}")
        numeric = sorted(fields - {"policy", "metric"})
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite {label} observations or confidence limits")
        if not frame.n_blocks.eq(6).all():
            raise ValueError("The figure requires all six independent seed blocks")
        point = frame["mean"] if label == "means" else frame.mean_difference
        tolerance = np.maximum(1.0, np.abs(point.to_numpy(dtype=float))) * 1e-11
        if ((frame.ci95_low - point > tolerance) | (point - frame.ci95_high > tolerance)).any():
            raise ValueError(f"A {label} confidence interval does not contain its estimate")
    if not means.n_runs.eq(72).all() or (means.population_std < 0).any():
        raise ValueError("Require 72 trajectories per condition and nonnegative population SD")
    mean_keys = ["policy", "kh", "p", "metric"]
    contrast_keys = ["kh", "p", "metric"]
    expected_means = {
        (policy, kh, p, metric) for policy in POLICIES for kh in HISTORIES for p in POSTS for metric in METRICS
    }
    expected_contrasts = {(kh, p, metric) for kh in HISTORIES for p in POSTS for metric in METRICS}
    if means.duplicated(mean_keys).any() or set(map(tuple, means[mean_keys].to_numpy())) != expected_means:
        raise ValueError("Mean table is not the complete two-policy/three-history/four-p/four-metric grid")
    if (
        contrasts.duplicated(contrast_keys).any()
        or set(map(tuple, contrasts[contrast_keys].to_numpy())) != expected_contrasts
    ):
        raise ValueError("Contrast table is not the complete three-history/four-p/four-metric grid")
    indexed = means.set_index(mean_keys)
    for row in contrasts.itertuples(index=False):
        opinion = indexed.loc[("OpinionM9", row.kh, row.p, row.metric), "mean"]
        structure = indexed.loc[("StructureM9", row.kh, row.p, row.metric), "mean"]
        if not math.isclose(row.mean_difference, opinion - structure, rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError(f"Op-minus-St contrast does not match the reported means: {row.kh}/{row.p}/{row.metric}")


def _records(frame, keys, fields):
    return frame.sort_values(keys)[fields].to_dict("records")


def _caption(candidate):
    common = (
        "History retention and reposting under StructureM9 and OpinionM9 recommendation. "
        "The fixed design crosses 12 preselected (alpha,q) settings, four repost probabilities "
        "p=0,0.1,0.25,0.5, three retained-post counts kh=0,2,6, and the two policies. All "
        "1,728 simulated trajectories are included. Each of six independent seed blocks shares "
        "its physical initial state across the current treatments; estimates average the same "
        "12 settings within each block. " + STATISTIC + " "
        "The four metrics are successful rewiring-event count over the whole observed trajectory, "
        "mean rewiring-event step divided by the run's activity time, the AUC of Is over normalized "
        "time [0,1], and terminal directed transitive closed-triad count. Normalized event time is "
        "a relative timing measure, not the absolute time of rewiring. No grouping or filtering "
        "uses the post-treatment pathway index. Estimates concern this fixed selected grid and "
        "finite observation horizons, including trajectories reaching their observation cap; "
        "they do not estimate a general parameter-population or asymptotic effect. "
    )
    details = {
        "rawline": (
            "Panels (a-d) show the four original metric means. Policy is encoded by color and "
            "kh by marker and line style. Error bars are 95% confidence intervals. Small fixed "
            "horizontal offsets separate overlapping treatments at the same p; connecting lines "
            "guide the eye. The linear vertical axes retain every interval and need not start at "
            "zero because the graphical marks are points and lines. Axis multipliers rescale "
            "units only; no values or intervals are transformed into percentages."
        ),
        "groupedbar": (
            "Rows show kh=0,2,6; columns show the four original metrics. Within each p group, "
            "color distinguishes the two policies. Bars start at zero and show original metric "
            "means; error bars show 95% confidence intervals. Each column uses the same linear "
            "scale across history rows, with axis multipliers specifying original-count units."
        ),
        "pairedheatmap": (
            "Panels (a-d) show paired OpinionM9-minus-StructureM9 differences in the four "
            "original metrics. Rows show kh=0,2,6 and columns show p. Each diverging color scale "
            "is symmetric about zero and colors encode the mean paired difference. Each cell "
            "prints the estimate and its [95% confidence interval] in the scaled units indicated "
            "in the panel title. Estimates use two decimal places and interval endpoints usually use one; "
            "near-zero endpoints retain two significant digits to avoid a rounded zero. "
            "The authenticated source tables retain full precision. No stars or thresholded "
            "significance labels are used. Positive differences indicate larger values under "
            "OpinionM9. These are raw differences, not percentage changes."
        ),
    }
    return common + details[candidate] + "\n"


def _write_text(path, text):
    with atomic_path(Path(path)) as temporary:
        temporary.write_text(text, encoding="utf-8")


def _axis_record(ax, *, metric, divisor, **identity):
    limits = [float(value) for value in ax.get_ylim()]
    return dict(
        metric=metric,
        **identity,
        display_divisor=float(divisor),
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
    )


def _finish(fig, stem, candidate, frame, panels, numerical_sha, root, *, extra=None):
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounding_box = fig.get_tightbbox(renderer)
    info = dict(
        candidate=candidate,
        numerical_sha256=numerical_sha,
        statistic=STATISTIC,
        plotted_rows=len(frame),
        figure_size_inches=[float(value) for value in fig.get_size_inches()],
        tight_bbox_inches=[float(value) for value in bounding_box.bounds],
        panels=panels(),
        extra=extra or {},
        files={},
    )
    for suffix in ("pdf", "png"):
        path = Path(str(stem) + "." + suffix)
        save_figure(
            fig, path, dpi=300, bbox_inches="tight", metadata={"Creator": "EHK history/reposting figure renderer"}
        )
        info["files"][suffix] = dict(path=path.relative_to(root).as_posix(), sha256=sha(path))
    caption = stem.with_name(stem.name + "_caption.txt")
    _write_text(caption, _caption(candidate))
    info["files"]["caption"] = dict(path=caption.relative_to(root).as_posix(), sha256=sha(caption))
    plt.close(fig)
    return info


def _rawline(means, stem, numerical_sha, root):
    setup_paper_params()
    fig, axes = plt.subplots(2, 2, figsize=(PAPER_WIDTH * 2 / 3, 5.6))
    for position, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
        divisor = RAW_DIVISORS[metric]
        endpoints = []
        for policy_index, policy in enumerate(POLICIES):
            for history_index, kh in enumerate(HISTORIES):
                block = means[(means.policy == policy) & (means.kh == kh) & (means.metric == metric)].sort_values("p")
                values = block["mean"].to_numpy(dtype=float) / divisor
                low = block.ci95_low.to_numpy(dtype=float) / divisor
                high = block.ci95_high.to_numpy(dtype=float) / divisor
                endpoints.extend(low.tolist() + high.tolist())
                shift = (history_index - 1) * 0.009 + (policy_index - 0.5) * 0.004
                ax.errorbar(
                    block.p.to_numpy(dtype=float) + shift,
                    values,
                    yerr=np.vstack((values - low, high - values)),
                    color=COLORS[policy],
                    marker=MARKERS[kh],
                    linestyle=LINESTYLES[kh],
                    linewidth=1.3,
                    markersize=4.2,
                    markeredgewidth=0.7,
                    capsize=2.2,
                    elinewidth=0.85,
                    capthick=0.85,
                    alpha=0.95,
                    zorder=3 + history_index,
                )
        low, high = min(endpoints), max(endpoints)
        span = max(high - low, abs(high) * 0.05, 0.001)
        ax.set_ylim(low - 0.1 * span, high + 0.1 * span)
        ax.set_xlim(-0.035, 0.535)
        ax.set_xticks(POSTS, [f"{p:g}" for p in POSTS])
        ax.set_xlabel(r"Repost probability $p$")
        ax.set_ylabel(RAW_LABELS[metric])
        ax.set_title(f"({chr(97 + position)})", loc="left")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if metric in ("rewiring_events", "closed_triads"):
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.grid(axis="y", alpha=0.22, ls="--", linewidth=0.7)
        ax.set_axisbelow(True)
    handles = [Line2D([0], [0], color=COLORS[policy], lw=2, label=POLICY_LABELS[policy]) for policy in POLICIES]
    handles += [
        Line2D([0], [0], color=".25", marker=MARKERS[kh], ls=LINESTYLES[kh], lw=1.2, ms=4.5, label=rf"$k_h={kh}$")
        for kh in HISTORIES
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.005),
        ncol=5,
        frameon=False,
        fontsize=9.5,
        columnspacing=1.3,
        handlelength=2.1,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=1.2, w_pad=1.0)

    def panels():
        return [
            _axis_record(ax, metric=metric, divisor=RAW_DIVISORS[metric], panel=chr(97 + i))
            for i, (ax, metric) in enumerate(zip(axes.flat, METRICS))
        ]

    return _finish(
        fig,
        stem,
        "rawline",
        means,
        panels,
        numerical_sha,
        root,
        extra=dict(
            colors=COLORS,
            markers={str(k): v for k, v in MARKERS.items()},
            horizontal_offsets="(history_index-1)*0.009 + (policy_index-0.5)*0.004; p units",
        ),
    )


def _groupedbar(means, stem, numerical_sha, root):
    setup_paper_params()
    fig, axes = plt.subplots(3, 4, figsize=(PAPER_WIDTH, 7.4), sharey="col", squeeze=False)
    for row, kh in enumerate(HISTORIES):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            divisor = RAW_DIVISORS[metric]
            for index, policy in enumerate(POLICIES):
                block = means[(means.kh == kh) & (means.policy == policy) & (means.metric == metric)].sort_values("p")
                mean = block["mean"].to_numpy(dtype=float) / divisor
                low = block.ci95_low.to_numpy(dtype=float) / divisor
                high = block.ci95_high.to_numpy(dtype=float) / divisor
                ax.bar(
                    np.arange(4) + (index - 0.5) * 0.33,
                    mean,
                    width=0.30,
                    yerr=np.vstack((mean - low, high - mean)),
                    color=COLORS[policy],
                    alpha=0.8,
                    edgecolor="black",
                    linewidth=0.6,
                    capsize=2,
                    error_kw=dict(elinewidth=0.9, capthick=0.9),
                    label=POLICY_LABELS[policy],
                )
            ax.set_xticks(np.arange(4), [f"{p:g}" for p in POSTS])
            ax.set_xlim(-0.6, 3.6)
            ax.set_xlabel(r"$p$")
            ax.set_ylabel(RAW_LABELS[metric], fontsize=11)
            ax.set_title(
                f"({chr(97 + row * 4 + col)})" + (rf"  $k_h={kh}$" if col == 0 else ""), loc="left", fontsize=11
            )
            ax.grid(axis="y", alpha=0.22, ls="--", linewidth=0.7)
            ax.set_axisbelow(True)
    for col, metric in enumerate(METRICS):
        selected = means[means.metric == metric]
        divisor = RAW_DIVISORS[metric]
        minimum = min(0.0, float(selected.ci95_low.min() / divisor))
        maximum = max(0.0, float(selected.ci95_high.max() / divisor))
        span = max(maximum - minimum, 0.001)
        axes[0, col].set_ylim(minimum - 0.05 * span if minimum < 0 else 0.0, maximum + 0.1 * span)
        for ax in axes[:, col]:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if metric in ("rewiring_events", "closed_triads"):
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
    handles = [
        Patch(facecolor=COLORS[policy], edgecolor="black", alpha=0.8, label=POLICY_LABELS[policy])
        for policy in POLICIES
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.3, w_pad=0.7)

    def panels():
        return [
            _axis_record(
                axes[row, col],
                metric=metric,
                divisor=RAW_DIVISORS[metric],
                kh=kh,
                panel=chr(97 + row * 4 + col),
                bar_baseline=0.0,
            )
            for row, kh in enumerate(HISTORIES)
            for col, metric in enumerate(METRICS)
        ]

    return _finish(
        fig, stem, "groupedbar", means, panels, numerical_sha, root, extra=dict(colors=COLORS, shared_axis="columns")
    )


def _symmetric_limit(values):
    maximum = float(np.max(np.abs(values)))
    if maximum == 0:
        return 1.0
    magnitude = 10.0 ** math.floor(math.log10(maximum))
    fraction = maximum / magnitude
    return next(step * magnitude for step in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0) if step >= fraction)


def _interval_endpoint(value):
    return (f"{value:.2g}" if 0 < abs(value) < 0.05 else f"{value:.1f}").replace("-", "−")


def _heatmap(contrasts, stem, numerical_sha, root):
    setup_paper_params()
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.0), constrained_layout=True)
    colorbars, limits = {}, {}
    lookup = contrasts.set_index(["kh", "p", "metric"])
    for position, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
        divisor = HEAT_DIVISORS[metric]
        matrix = np.asarray(
            [[lookup.loc[(kh, p, metric), "mean_difference"] / divisor for p in POSTS] for kh in HISTORIES]
        )
        limit = _symmetric_limit(matrix)
        limits[metric] = limit
        im = ax.imshow(matrix, origin="upper", aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        for row, kh in enumerate(HISTORIES):
            for col, p in enumerate(POSTS):
                record = lookup.loc[(kh, p, metric)]
                mean, lo, hi = [float(record[key]) / divisor for key in ("mean_difference", "ci95_low", "ci95_high")]
                rgba = im.cmap(im.norm(mean))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                color = "white" if luminance < 0.52 else "black"
                ax.text(
                    col,
                    row - 0.13,
                    f"{mean:+.2f}".replace("-", "−"),
                    ha="center",
                    va="center",
                    fontsize=10.2,
                    color=color,
                )
                text = f"[{_interval_endpoint(lo)},{_interval_endpoint(hi)}]"
                ax.text(col, row + 0.20, text, ha="center", va="center", fontsize=8.4, color=color)
        ax.set_xticks(np.arange(4), [f"{p:g}" for p in POSTS])
        ax.set_yticks(np.arange(3), [str(kh) for kh in HISTORIES])
        ax.set_xticks(np.arange(-0.5, 4.0, 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, 3.0, 1.0), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel(r"$p$")
        ax.set_ylabel(r"$k_h$")
        ax.set_title(f"({chr(97 + position)}) " + HEAT_LABELS[metric], loc="left", fontsize=10.5, pad=7)
        bar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.035, ticks=[-limit, -limit / 2, 0.0, limit / 2, limit])
        bar.ax.tick_params(labelsize=8.5)
        colorbars[metric] = bar

    def panels():
        result = []
        for i, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
            record = _axis_record(ax, metric=metric, divisor=HEAT_DIVISORS[metric], panel=chr(97 + i))
            record.update(
                color_scale=dict(
                    cmap="RdBu_r",
                    display_limits=[-limits[metric], limits[metric]],
                    raw_limits=[-limits[metric] * HEAT_DIVISORS[metric], limits[metric] * HEAT_DIVISORS[metric]],
                    ticks=[float(value) for value in colorbars[metric].get_ticks()],
                    positive="OpinionM9 minus StructureM9 > 0",
                    position=[float(value) for value in colorbars[metric].ax.get_position().bounds],
                ),
                heatmap_rows=list(HISTORIES),
                heatmap_columns=list(POSTS),
                cell_text="mean_difference/divisor signed .2f; CI .1f except nonzero |endpoint|<.05 uses .2g",
            )
            # The heatmap's y axis is a categorical history coordinate, not a metric scale.
            record.pop("raw_ylim")
            result.append(record)
        return result

    return _finish(
        fig,
        stem,
        "pairedheatmap",
        contrasts,
        panels,
        numerical_sha,
        root,
        extra=dict(
            estimate="paired raw OpinionM9 minus StructureM9",
            stars=False,
            interval="95% CI in every cell; not SD",
            color="mean difference only",
        ),
    )


def _publish_selected(output, receipt, candidate):
    if candidate not in receipt["candidates"]:
        raise ValueError(f"Candidate was not rendered: {candidate}")
    specification = receipt["candidates"][candidate]
    selected = {}
    for format_, suffix in (("pdf", ".pdf"), ("png", ".png"), ("caption", "_caption.txt")):
        identity = specification["files"][format_]
        source = (output / identity["path"]).resolve()
        if not source.is_relative_to(output) or not source.is_file() or sha(source) != identity["sha256"]:
            raise ValueError(f"Candidate output changed before selection: {source}")
        target = output / ("f_history_reposting" + suffix)
        if target.resolve() != source:
            with atomic_path(target) as temporary:
                shutil.copyfile(source, temporary)
        selected[format_] = dict(path=target.relative_to(output).as_posix(), sha256=sha(target))
    receipt["selected"] = candidate
    receipt["selected_files"] = selected
    receipt["files"] = {
        identity["path"]: identity["sha256"]
        for information in receipt["candidates"].values()
        for identity in information["files"].values()
    }
    receipt["files"].update({identity["path"]: identity["sha256"] for identity in selected.values()})
    atomic_json(output / "plot_receipt.json", receipt)
    return receipt


def select_candidate(output: Path, candidate: str):
    """Publish one already-rendered candidate, retaining its matching caption and identity."""
    output = Path(output).expanduser().resolve()
    receipt = json.loads((output / "plot_receipt.json").read_bytes())
    return _publish_selected(output, receipt, candidate)


def plot(tables: Path, output: Path, *, layout="pairedheatmap", candidates=True):
    """Render the chosen layout (default paired heatmap) and optional publication alternatives.

    ``layout`` selects rawline, groupedbar or pairedheatmap. With candidates=False,
    only that layout is rendered at the selected f_history_reposting destination.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown publication layout {layout!r}; choose one of {LAYOUTS}")
    means, contrasts, source_files, source_receipt = _read_tables(tables)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    mean_fields = [
        "policy",
        "kh",
        "p",
        "metric",
        "n_runs",
        "n_blocks",
        "mean",
        "population_std",
        "ci95_low",
        "ci95_high",
    ]
    contrast_fields = ["kh", "p", "metric", "n_blocks", "mean_difference", "ci95_low", "ci95_high"]
    mean_hash = fingerprint(_records(means, ["policy", "kh", "p", "metric"], mean_fields))
    contrast_hash = fingerprint(_records(contrasts, ["kh", "p", "metric"], contrast_fields))
    rendered = {}
    if candidates:
        destination = output / "candidates"
        destination.mkdir(parents=True, exist_ok=True)
        rendered["rawline"] = _rawline(means, destination / "raw_means", mean_hash, output)
        rendered["groupedbar"] = _groupedbar(means, destination / "grouped_bars", mean_hash, output)
        rendered["pairedheatmap"] = _heatmap(contrasts, destination / "paired_contrasts", contrast_hash, output)
    else:
        renderer, values, numerical_hash = {
            "rawline": (_rawline, means, mean_hash),
            "groupedbar": (_groupedbar, means, mean_hash),
            "pairedheatmap": (_heatmap, contrasts, contrast_hash),
        }[layout]
        rendered[layout] = renderer(values, output / "f_history_reposting", numerical_hash, output)
    receipt = dict(
        schema=1,
        renderer="history-reposting-publication-v1",
        code_sha256=sha(Path(__file__)),
        plotting_sources_sha256={
            module.__name__: sha(Path(module.__file__)) for module in (plotting_core, plotting_files)
        },
        source_files=source_files,
        source_analysis_schema=source_receipt.get("schema"),
        design=dict(
            policies=list(POLICIES),
            histories=list(HISTORIES),
            repost_probabilities=list(POSTS),
            selected_alpha_q_settings=12,
            independent_seed_blocks=6,
            trajectories_per_condition=72,
            total_trajectories=1728,
            mean_rows=len(means),
            paired_contrast_rows=len(contrasts),
        ),
        statistic=STATISTIC,
        numerical_sha256=dict(means=mean_hash, policy_contrasts=contrast_hash),
        candidates=rendered,
        default_candidate=layout,
        versions=dict(matplotlib=matplotlib.__version__, numpy=np.__version__, pandas=pd.__version__),
    )
    return _publish_selected(output, receipt, layout)
