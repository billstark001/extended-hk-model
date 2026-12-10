"""Compact d–f line panels from authenticated, saved bridge statistics.

Lines show the median simulation summary and bars span its first and third
quartiles. The bars describe a fixed-design distribution, not uncertainty of
the median. Pooling policies gives each policy/parameter-cell stratum equal
weight; it never averages policy quantiles or pools individual episodes.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, MaxNLocator, NullLocator

from common.io.paths import reject_output_overlap
from common.io.references import resolve_path
from common.plotting import setup_paper_params
from common.plotting.figures import numeric_log_ticks
from common.statistics import box_summary
from experiments.paper.reposting.natural_evolution.analysis import AnalysisTables
from experiments.paper.reposting.natural_evolution.design import DESIGNS, POINTS
from experiments.paper.reposting.natural_evolution.figure_style import CHANNEL_COLORS, CHANNELS, P_VALUES, POLICIES

METRICS = ("mean_count", "loss_intensity", "regeneration_intensity", "rmst")
CELLS = tuple(f"a{alpha:g}_q{q:g}" for alpha, q in POINTS)
PANEL_METRICS = (("mean_count",), ("loss_intensity", "regeneration_intensity"), ("rmst",))
TITLES = ("Bridge stock", "Loss and regeneration", "Continuous qualification")
EVENT_STYLES = {"loss_intensity": "-", "regeneration_intensity": "--"}


def _finite(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _compact(row: Mapping[str, Any], *, strata: int, missing: Sequence[str] = ()) -> dict[str, Any]:
    """Use one scalar-only schema for pooled and already exported policy rows."""
    return dict(
        policy=row["policy"],
        p=row["p"],
        channel=row["channel"],
        metric=row["metric"],
        median=row.get("median"),
        q1=row.get("q1"),
        q3=row.get("q3"),
        mean=row.get("mean"),
        selected_n=row["selected_n"],
        valid_n=row["valid_n"],
        na_n=row["na_n"],
        strata_expected=strata,
        strata_supported=strata - len(missing),
        missing_strata=json.dumps(list(missing)),
        status=row["status"],
        quantile_method="weighted_empirical_left",
        na_reasons=row.get("na_reasons", "{}"),
    )


def summarize_pooled(
    points: Iterable[Mapping[str, Any]],
    *,
    cells: Sequence[str] = CELLS,
    policies: Sequence[str] = POLICIES,
    p_values: Sequence[float] = P_VALUES,
) -> list[dict[str, Any]]:
    """Equal-stratum mixtures of per-simulation summaries, with explicit NA.

    Each supported cell/policy gets one unit of mixture mass and its finite
    simulation summaries divide that mass equally. An entirely unsupported
    designed stratum makes the mixture unavailable. Partial missingness within
    a supported stratum is retained in the counts, as in the existing analysis.
    """
    expected = set(product(policies, cells))
    if not expected or len(expected) != len(policies) * len(cells):
        raise ValueError("unique, nonempty policy and parameter-cell strata required")
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    seen: set[tuple[Any, ...]] = set()
    identities: dict[str, tuple[Any, ...]] = {}
    for row in points:
        if (row.get("policy"), row.get("parameter_cell")) not in expected:
            raise ValueError("bridge line data contain an unplanned policy/cell stratum")
        if row.get("p") not in p_values or row.get("channel") not in CHANNELS or row.get("metric") not in METRICS:
            raise ValueError("bridge line data contain an unplanned plotted dimension")
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("bridge simulation summary has no identity")
        identity = (row["policy"], row["parameter_cell"], row["p"])
        if identifier in identities and identities[identifier] != identity:
            raise ValueError("bridge simulation identity changes between plotted metrics")
        identities[identifier] = identity
        key = (identifier, row["channel"], row["metric"])
        if key in seen:
            raise ValueError("duplicate bridge simulation summary in plotted slice")
        seen.add(key)
        groups[row["p"], row["channel"], row["metric"]].append(row)
    result = []
    for p, channel, metric in product(p_values, CHANNELS, METRICS):
        block = groups[p, channel, metric]
        valid = [row for row in block if _finite(row.get("value"))]
        counts = Counter((row["policy"], row["parameter_cell"]) for row in valid)
        missing = sorted(f"{policy}:{cell}" for policy, cell in expected - counts.keys())
        weights = [1 / counts[row["policy"], row["parameter_cell"]] for row in valid]
        stats = box_summary([row["value"] for row in valid], weights=weights) if not missing else box_summary([])
        reasons = Counter(str(row.get("status")) for row in block if not _finite(row.get("value")))
        combined = dict(
            policy="pooled",
            p=p,
            channel=channel,
            metric=metric,
            **stats,
            selected_n=len(block),
            valid_n=len(valid),
            na_n=len(block) - len(valid),
            status="missing_cell_support" if missing else "estimated",
            na_reasons=json.dumps(dict(reasons), sort_keys=True),
        )
        result.append(_compact(combined, strata=len(expected), missing=missing))
    return result


def load_line_data(
    analysis_directory, output_directory, *, horizon=128, tau=16, window_kind="epoch_age"
) -> dict[str, Any]:
    """Authenticate once and select the small main-window plotted slice.

    The original native inputs and all paths protected by the published
    analysis remain write-protected even when they are currently unavailable.
    No source simulations, native collection databases or survival estimators
    are opened by this operation.
    """
    analysis_directory = resolve_path(analysis_directory, base=Path.cwd())
    reject_output_overlap(output_directory, (analysis_directory,))
    with AnalysisTables(analysis_directory) as tables:
        reject_output_overlap(output_directory, (row["path"] for row in tables.binding["protected_inputs"]))
        receipt, binding = tables.receipt, tables.binding
        profile = receipt.get("study_profile")
        if profile not in ("six_point", "smoke"):
            raise ValueError("bridge lines require the fixed six-point or its smoke design")
        p_values = DESIGNS.select(profile)[0].reposts
        base = dict(scope="union", window_kind=window_kind, horizon=horizon, channel=CHANNELS)
        plain = dict(base, metric=METRICS[:-1], tau=None, weighting=None, entry_class=None)
        survival = dict(base, metric="rmst", tau=tau, weighting="holder", entry_class="onset_known")
        points = list(tables.rows("run_metrics", filters=plain))
        points.extend(tables.rows("run_metrics", filters=survival))
        boxes = list(tables.rows("box_summaries", filters=dict(plain, pathway="all", level="equal_cell")))
        boxes.extend(tables.rows("box_summaries", filters=dict(survival, pathway="all", level="equal_cell")))
    if not points:
        raise ValueError("requested bridge horizon/tau/window has no exported analysis")
    if any(row.get("side") is not None for row in points):
        raise ValueError("union bridge slice contains an independent side ledger")
    identities = {row["id"] for row in points}
    if identities != {row["task_id"] for row in binding["source_snapshot"]}:
        raise ValueError("plotted bridge slice does not cover the frozen selected simulations")
    if len(points) != len(identities) * len(CHANNELS) * len(METRICS):
        raise ValueError("incomplete bridge simulation grid in plotted slice")
    summaries = summarize_pooled(points, p_values=p_values)
    by_policy = {}
    for row in boxes:
        if row["policy"] not in POLICIES or row["p"] not in p_values:
            raise ValueError("unplanned policy summary in plotted slice")
        key = (row["policy"], row["p"], row["channel"], row["metric"])
        if key in by_policy:
            raise ValueError("duplicate exported policy summary in plotted slice")
        missing = json.loads(row["missing_cells"])
        if row["cells_expected"] != len(CELLS):
            raise ValueError("exported policy summary differs from six-cell design")
        by_policy[key] = _compact(row, strata=len(CELLS), missing=missing)
    expected_keys = set(product(POLICIES, p_values, CHANNELS, METRICS))
    if by_policy.keys() != expected_keys:
        raise ValueError("incomplete exported policy summary grid in plotted slice")
    summaries.extend(by_policy[key] for key in sorted(by_policy))
    return dict(
        summaries=summaries,
        receipt=receipt,
        binding=binding,
        horizon=horizon,
        tau=tau,
        window_kind=window_kind,
        p_values=list(p_values),
    )


def _stock_axis(ax: Axes, summaries: Sequence[Mapping[str, Any]]) -> None:
    """Fit the displayed stock quartiles, preserving actual zeros and NA.

    Positive stocks use a padded log range rather than a zero baseline. The
    same records can be supplied to multiple axes for a fair shared range.
    """
    values = [
        row[field]
        for row in summaries
        if row.get("metric") == "mean_count"
        and row.get("status") == "estimated"
        and all(_finite(row.get(key)) for key in ("q1", "median", "q3"))
        for field in ("q1", "q3")
    ]
    if any(value < 0 for value in values):
        raise ValueError("bridge stock quartiles must be nonnegative")
    low, high = (min(values), max(values)) if values else (0.0, 0.0)
    if low > 0:
        padding = max(0.12 * math.log(high / low), math.log(1.12))
        limits = low * math.exp(-padding), high * math.exp(padding)
        ax.set_yscale("log")
        ax.set_ylim(*limits)
        numeric_log_ticks(ax)
        if limits[1] / limits[0] < 10:
            candidates = LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 6, 8), numticks=16).tick_values(*limits)
            ticks = candidates[(candidates >= limits[0]) & (candidates <= limits[1])]
            if len(ticks) < 3:
                candidates = MaxNLocator(nbins=4, min_n_ticks=3).tick_values(*limits)
                ticks = candidates[(candidates >= limits[0]) & (candidates <= limits[1])]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_yscale("symlog", linthresh=min(1.0, high) if high > 0 else 1.0, linscale=0.6)
        ax.set_ylim(0, high * 1.15 if high > 0 else 1.0)


def draw_line_panels(
    axes: Sequence[Axes],
    summaries: Sequence[Mapping[str, Any]],
    *,
    policy="pooled",
    tau=16,
    labels=("d", "e", "f"),
    show_legends=True,
    channels=CHANNELS,
    channel_spacing=0.,
) -> None:
    """Draw median/IQR curves, breaking lines at NA rather than inventing zero."""
    if len(axes) != 3 or len(labels) != 3:
        raise ValueError("three bridge axes and labels required")
    if not channels or len(set(channels)) != len(channels) or any(channel not in CHANNELS for channel in channels):
        raise ValueError("unique, nonempty bridge channels required")
    if not math.isfinite(channel_spacing) or channel_spacing < 0:
        raise ValueError("channel spacing must be finite and nonnegative")
    chosen = [row for row in summaries if row["policy"] == policy and row["channel"] in channels]
    lookup = {(row["p"], row["channel"], row["metric"]): row for row in chosen}
    if not chosen or len(lookup) != len(chosen):
        raise ValueError("nonempty, unique bridge line summaries required")
    p_values = sorted({row["p"] for row in chosen})
    for panel, (ax, metrics, title, label) in enumerate(zip(axes, PANEL_METRICS, TITLES, labels)):
        for metric, channel in product(metrics, channels):
            records = [lookup.get((p, channel, metric)) for p in p_values]
            available = [
                row is not None
                and row.get("status") == "estimated"
                and all(_finite(row.get(field)) for field in ("median", "q1", "q3"))
                for row in records
            ]
            centers = np.array([row["median"] if valid and row else np.nan for row, valid in zip(records, available)])
            low = np.array([row["q1"] if valid and row else np.nan for row, valid in zip(records, available)])
            high = np.array([row["q3"] if valid and row else np.nan for row, valid in zip(records, available)])
            if np.any(low > centers) or np.any(high < centers):
                raise ValueError("bridge quartiles do not bracket their median")
            ax.errorbar(
                np.asarray(p_values) + (channels.index(channel) - (len(channels) - 1) / 2) * channel_spacing,
                centers,
                yerr=np.array([centers - low, high - centers]),
                color=CHANNEL_COLORS[channel],
                linestyle=EVENT_STYLES.get(metric, "-"),
                linewidth=1.4,
                marker=None,
                elinewidth=0.75,
                capsize=2.4,
                capthick=0.75,
            )
        ax.set_title(f"({label}) {title}", loc="left")
        ax.set_xlabel(r"Repost probability $p$")
        ax.set_xticks(p_values, [f"{p:g}" for p in p_values])
        ax.set_xlim(-0.025, 0.525)
        if panel == 2:
            ax.set_ylabel(rf"RMST$_{{{tau:g}}}$ (simulation rounds)")
            ax.set_ylim(0, tau * 1.04)
        elif panel == 1:
            ax.set_yscale("symlog", linthresh=1, linscale=0.6)
            ax.set_ylim(bottom=0)
            ax.set_ylabel("Events / 1,000 at-risk\nholder-rounds")
        else:
            _stock_axis(ax, chosen)
            ax.set_ylabel("Time-averaged bridge holders")
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
    if show_legends:
        axes[0].legend(
            handles=[Line2D([], [], color=CHANNEL_COLORS[c], label=c) for c in channels],
            loc="lower left",
            ncol=3,
            fontsize=8,
            handlelength=1.7,
            columnspacing=0.9,
        )
        axes[1].legend(
            handles=[
                Line2D([], [], color=".3", linestyle=style, label=label)
                for style, label in (("-", "Loss"), ("--", "Regeneration"))
            ],
            loc="lower right",
            fontsize=8,
            handlelength=2.2,
        )


def line_caption(data: Mapping[str, Any], *, policy_split=False) -> str:
    receipt = data["receipt"]
    qualifier = "SMOKE; " if receipt.get("study_profile") == "smoke" else ""
    qualifier += "PRELIMINARY; " if receipt.get("preliminary") else ""
    weighting = "Equal cell weights within each policy" if policy_split else "Equal policy × parameter-cell weights"
    return (
        f"{qualifier}Bridge sample: {receipt.get('measured_runs')}/{receipt.get('selected_runs')} measured; "
        f"{receipt.get('unavailable_runs', 0)} source unavailable. "
        "Lines: median; bars: interquartile range (not confidence intervals).\n"
        f"{weighting}; first union epoch, H={data['horizon']}; "
        "continuous durations retain the recorded censoring rules."
    )


def render_policy_supplement(data: Mapping[str, Any]) -> Figure:
    """Opinion above Structure, with the same estimands as the pooled main row."""
    setup_paper_params()
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.5), layout="constrained")
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        engine.set(w_pad=0.07, h_pad=0.10, wspace=0.06, hspace=0.13)
    for row, (policy, name) in enumerate(zip(POLICIES, ("Opinion", "Structure"))):
        labels = tuple("abcdef"[3 * row : 3 * row + 3])
        draw_line_panels(axes[row], data["summaries"], policy=policy, tau=data["tau"], labels=labels)
        axes[row, 0].set_title(f"({labels[0]}) {name} · Bridge stock", loc="left")
    policy_summaries = [row for row in data["summaries"] if row["policy"] in POLICIES]
    for ax in axes[:, 0]:
        _stock_axis(ax, policy_summaries)
    fig.supxlabel(line_caption(data, policy_split=True), fontsize=8)
    return fig
