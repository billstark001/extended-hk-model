"""Plot fixed-window activity versus influence from authenticated cell means."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common.io.json import atomic_json, read_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from ehk.plotting import activity
from experiments.paper.main_scan.activity_platform import design, fixed_windows, plot
from experiments.paper.main_scan.activity_platform.design import AXIS, PS
from experiments.paper.main_scan.activity_platform.fixed_windows import FIXED_WINDOWS

# The overlapping total [0,128) remains in the tables.
STYLES = dict(zip(FIXED_WINDOWS[:-1], (("-", "o"), ("--", "s"), ("-.", "D"), (":", "^")), strict=True))
ROWS = {
    "h_inferred": r"Rescaled rewiring $\bar R/q$",
    "m_inferred": r"Rescaled displacement $\bar V/\alpha$",
    "R": r"Completed rewiring $\bar R$",
    "V": r"Opinion displacement $\bar V$",
}


def load(path):
    """Validate the fixed-window keys, support and intervals, allowing partial designs."""
    frame = pd.read_csv(path)
    keys = activity.KEY + ["start", "stop", "metric"]
    required = set(keys + ["n", "selected", "mean", "low", "high"])
    if not required.issubset(frame):
        raise ValueError(f"missing window fields: {sorted(required - set(frame))}")
    if frame.empty or frame.duplicated(keys).any():
        raise ValueError("empty or duplicated fixed-window cells")
    for section, a, q in frame[["slice", "alpha", "q"]].drop_duplicates().itertuples(index=False, name=None):
        if section != design.declared_slice(a, q):
            raise ValueError("parameters disagree with declared slice")
    if (
        not frame.p.isin(PS).all()
        or not frame.policy.isin(activity.POLICIES).all()
        or not frame.metric.isin(ROWS).all()
    ):
        raise ValueError("unknown repost probability, policy or activity metric")
    windows = pd.MultiIndex.from_frame(frame[["start", "stop"]])
    if not windows.isin(FIXED_WINDOWS).all():
        raise ValueError("unknown fixed window")
    if not frame.n.between(0, frame.selected).all() or not (frame.n % 1 == 0).all():
        raise ValueError("invalid window support")
    observed = frame.n > 0
    if not np.isfinite(frame.loc[observed, "mean"]).all() or (frame["mean"] < 0).any():
        raise ValueError("invalid observed mean")
    interval = frame[["low", "high"]]
    if (interval.notna().ne(frame.n > 1, axis=0)).any().any() or np.isinf(interval).any().any():
        raise ValueError("invalid window interval")
    if ((frame.low > frame["mean"]) | (frame.high < frame["mean"])).any():
        raise ValueError("interval does not contain its mean")
    shown = frame.loc[windows.isin(list(STYLES))]
    if shown.empty:
        raise ValueError("no individual windows to plot")
    return shown


def window_figure(frame, section):
    """Draw all grid positions, breaking lines at absent or unsupported cells."""
    data = frame[(frame["slice"] == section) & (frame.n > 0)]
    fig, axes = plt.subplots(4, 4, figsize=(15, 10.8), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.14, top=0.83, hspace=0.18, wspace=0.11)
    for i, (metric, label) in enumerate(ROWS.items()):
        row = data[data.metric == metric]
        low, high = activity.limits(row, metric) if len(row) else (0, 1.05)
        if metric == "h_inferred":
            high = max(high, 1.05)
        axes[i, 0].set_ylabel(label, labelpad=8)
        for j, p in enumerate(PS):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_xlim(AXIS[0] / 1.2, AXIS[-1] * 1.2)
            ax.set_ylim(low, high)
            ax.set_xticks(AXIS, [f"{a:g}".lstrip("0") for a in AXIS])
            ax.minorticks_off()
            ax.tick_params(labelsize=8.5)
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", color="#DDDDDD", lw=0.55)
            if metric == "h_inferred":
                ax.axhline(1, color=".60", ls="--", lw=0.7)
            cell = row[row.p == p]
            if i == 0:
                support = f"n = {cell.n.min():g}–{cell.n.max():g}" if len(cell) else "No runs"
                if cell.n.nunique() == 1:
                    support = f"n = {cell.n.iloc[0]:g}"
                ax.set_title(rf"$p={p:g}$    {support}", fontsize=10, pad=8)
            if cell.empty:
                ax.text(0.5, 0.5, "No observations", ha="center", transform=ax.transAxes, color=".50", fontsize=9)
            for (policy, start, stop), group in cell.groupby(["policy", "start", "stop"]):
                curve = group.set_index("alpha").reindex(AXIS)
                color = activity.POLICIES[policy][1]
                style, marker = STYLES[start, stop]
                ax.plot(AXIS, curve["mean"], color=color, ls=style, marker=marker, ms=3, lw=1.2)
                ax.fill_between(AXIS, curve.low, curve.high, color=color, alpha=0.08, linewidth=0)
    diagonal = section == "diagonal"
    title = r"Diagonal ($q=\alpha$)" if diagonal else r"Antidiagonal (reversed $q$ grid)"
    fig.suptitle(rf"Activity over fixed update windows   ·   {title}, $k_h=0$", y=0.97, fontsize=15)
    handles = [Line2D([], [], color=c, lw=2, label=name) for name, c in activity.POLICIES.values()]
    handles.extend(
        Line2D([], [], color=".25", ls=ls, marker=mk, ms=4, label=f"[{a}, {b})") for (a, b), (ls, mk) in STYLES.items()
    )
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.525, 0.932), frameon=False)
    xlabel = r"Influence parameter $\alpha$"
    if not diagonal:
        xlabel += r"     ($q$ from left to right is " + ", ".join(f"{a:g}" for a in reversed(AXIS)) + ")"
    fig.supxlabel(xlabel, y=0.08, fontsize=11)
    plot.footer(
        fig,
        "Lines show equal-run means. Shading shows 95% Student t intervals across runs. "
        "Each window includes only runs that cover every update in it.",
        y=0.04,
    )
    return fig


def render(input_path, output, *, overwrite=False):
    """Authenticate the window analysis and render the available slices."""
    root = resolve_path(input_path, base=Path.cwd())
    output = Path(output).expanduser().resolve()
    source, analysis = root / "cell_windows.csv", root / "fixed_windows_receipt.json"
    reject_output_overlap(output, [source, analysis])
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise ValueError("output is nonempty; choose a new directory or explicitly pass --overwrite")
    inputs = {f: sha(f) for f in (source, analysis)}
    hashes = {portable_path(f, base=output): digest for f, digest in inputs.items()}
    receipt = read_json(analysis)
    expected = receipt.get("output_sha256", {}).get(source.name)
    if receipt.get("schema") != fixed_windows.SCHEMA or expected != inputs[source]:
        raise ValueError("fixed-window receipt does not authenticate cell_windows.csv")
    files = [Path(m.__file__) for m in (activity, design, fixed_windows, plot)] + [Path(__file__)]
    code = source_hashes(files, root=plot.REPO_ROOT)
    frame = load(source)
    products = {}
    with plt.rc_context():
        plot.style()
        for section in sorted(frame["slice"].unique()):
            fig = window_figure(frame, section)
            try:
                for ext in ("pdf", "png"):
                    path = output / f"activity_windows_{section}.{ext}"
                    plot._save_figure(fig, path, dpi=180)
                    products[path.name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
            finally:
                plt.close(fig)
    if any(sha(f) != digest for f, digest in inputs.items()) or code != source_hashes(files, root=plot.REPO_ROOT):
        raise ValueError("plot input or source changed during rendering")
    result = {
        "schema": "ehk-activity-window-plots-v1",
        "path_base": "receipt-directory",
        "input_sha256": hashes,
        "source_code": code,
        "windows": list(STYLES),
        "omitted_window": FIXED_WINDOWS[-1],
        "outputs": products,
    }
    atomic_json(output / "window_plot_receipt.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Directory produced by fixed-windows")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    return render(args.input, args.output, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
