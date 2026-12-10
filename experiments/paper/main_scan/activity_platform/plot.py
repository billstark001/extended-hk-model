"""Render full-design activity books from saved observed-run summaries.

Run ``python -m experiments.paper.main_scan.activity_platform.plot --help``.
Input is an external collection's cell_time.csv or an explicit CSV; no raw
simulation or manuscript checkout is required.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from common.io.atomic import atomic_path
from common.io.json import atomic_json, sha
from common.io.references import portable_path, resolve_path, source_hashes
from ehk.plotting import activity as activity_plotting
from ehk.plotting.activity import KEY, METRICS, POLICIES, coverage, draw, limits, linear_core, validate_time_table
from experiments.paper.main_scan.activity_platform import design
from experiments.paper.main_scan.activity_platform.design import AXIS, PS

REPO_ROOT = Path(__file__).resolve().parents[4]


def load(path):
    """Load R,V and optional legacy rescalings for all 128 policy cells."""
    table = validate_time_table(pd.read_csv(path))
    expected = {
        (s, a, (a if s == "diagonal" else AXIS[7 - i]), p, alg)
        for s in ("diagonal", "antidiagonal")
        for i, a in enumerate(AXIS)
        for p in PS
        for alg in POLICIES
    }
    actual = set(table[KEY].drop_duplicates().itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f"configuration coverage differs: missing {expected - actual}, extra {actual - expected}")
    return table


def _save_figure(figure, path, **kwargs):
    with atomic_path(path) as temporary:
        figure.savefig(temporary, format=path.suffix.lstrip("."), **kwargs)


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "mathtext.fontset": "dejavuserif",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def footer(fig, text, *, y=0.015):
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=8)


def detail_pages(table, output, label, yscale):
    outputs, pages = [], []
    for slice_name in ("diagonal", "antidiagonal"):
        tag = "_symlogy" if yscale == "symlog" else ""
        path = output / f"activity_time_{slice_name}{tag}.pdf"
        with atomic_path(path) as temporary, PdfPages(temporary) as pdf:
            for i, alpha in enumerate(AXIS):
                q = alpha if slice_name == "diagonal" else AXIS[7 - i]
                own = table[(table["slice"] == slice_name) & (table.alpha == alpha) & (table.q == q)]
                endpoint = int(own.step.max())
                fig, axes = plt.subplots(2, 4, figsize=(15.4, 7.5), sharex=True)
                fig.subplots_adjust(left=0.08, right=0.985, top=0.82, bottom=0.16, hspace=0.32, wspace=0.22)
                fig.suptitle(
                    f"{slice_name.title()} {i + 1}/8: " + rf"$\alpha={alpha:g},\ q={q:g}$" + f" | {label}",
                    fontsize=16,
                    y=0.976,
                )
                fig.legend(
                    [Line2D([], [], color=v[1], lw=2) for v in POLICIES.values()],
                    [v[0] for v in POLICIES.values()],
                    loc="upper center",
                    ncol=2,
                    bbox_to_anchor=(0.52, 0.95),
                    frameon=False,
                    fontsize=11,
                )
                zeros = 0
                for row, metric in enumerate(("R", "V")):
                    ylabel = METRICS[metric]
                    ylim = limits(own, metric, yscale)
                    core = linear_core(own, metric)
                    for col, p in enumerate(PS):
                        ax = axes[row, col]
                        cell = own[own.p == p]
                        support, count = draw(
                            ax, cell, metric, endpoint, ylim, detail=True, yscale=yscale, linthresh=core
                        )
                        zeros += count
                        if row == 0:
                            ax.set_title(rf"Repost probability $p={p:g}$", fontsize=11, pad=23)
                            ax.text(
                                0.5,
                                1.035,
                                "Observed n: " + support,
                                transform=ax.transAxes,
                                ha="center",
                                fontsize=8,
                                color="#555555",
                            )
                        if col == 0:
                            ax.set_ylabel(
                                ylabel + (f"\nsymlog y, core={core:.2g}" if yscale == "symlog" else ""), fontsize=10
                            )
                        if row == 1:
                            ax.set_xlabel("Native update t (symlog; linear near 0)", fontsize=9)
                footer(
                    fig,
                    "Raw cell means; bands: 95% t intervals across observed runs. No temporal smoothing or zero filtering.\n"
                    "Gray background starts when at least one policy has fewer observed runs than initially; subsequent means use changing support."
                    + (
                        "\nCI lower tails clipped at physical zero for display; table unchanged."
                        if yscale == "symlog"
                        else ""
                    ),
                )
                pdf.savefig(fig)
                png = output / f"activity_time_{slice_name}{tag}_{i + 1:02d}.png"
                _save_figure(fig, png, dpi=145)
                pages.append(
                    {
                        "slice": slice_name,
                        "alpha": alpha,
                        "q": q,
                        "page": i + 1,
                        "last_step": endpoint,
                        "zero_points": zeros,
                        "png": png.name,
                    }
                )
                outputs.append(png)
                plt.close(fig)
        outputs.append(path)
    return outputs, pages


def atlases(table, output, label, yscale, metrics):
    outputs = []
    for metric in metrics:
        tag = "_symlogy" if yscale == "symlog" else ""
        path = output / f"activity_atlas_{metric}{tag}.pdf"
        with atomic_path(path) as temporary, PdfPages(temporary) as pdf:
            for slice_name in ("diagonal", "antidiagonal"):
                fig, axes = plt.subplots(8, 4, figsize=(15.4, 24.6), sharex="row")
                fig.subplots_adjust(left=0.11, right=0.985, top=0.93, bottom=0.055, hspace=0.30, wspace=0.20)
                fig.suptitle(f"{slice_name.title()}: {METRICS[metric]} | {label}", fontsize=17, y=0.99)
                fig.legend(
                    [Line2D([], [], color=v[1], lw=2) for v in POLICIES.values()],
                    [v[0] for v in POLICIES.values()],
                    loc="upper center",
                    ncol=2,
                    bbox_to_anchor=(0.54, 0.978),
                    frameon=False,
                    fontsize=12,
                )
                slice_data = table[table["slice"] == slice_name]
                for i, alpha in enumerate(AXIS):
                    q = alpha if slice_name == "diagonal" else AXIS[7 - i]
                    own = slice_data[(slice_data.alpha == alpha) & (slice_data.q == q)]
                    endpoint = int(own.step.max())
                    # Normalized coefficients share scales across all alpha/q rows.
                    scale_data = table if metric in ("h_inferred", "m_inferred") else own
                    ylim = limits(scale_data, metric, yscale)
                    core = linear_core(scale_data, metric)
                    for col, p in enumerate(PS):
                        ax = axes[i, col]
                        support, _ = draw(ax, own[own.p == p], metric, endpoint, ylim, yscale=yscale, linthresh=core)
                        if i == 0:
                            ax.set_title(rf"$p={p:g}$", fontsize=12, pad=10)
                        if col == 0:
                            symbol = {"h_inferred": r"$\widehat h(t)$", "m_inferred": r"$\widehat m(t)$"}.get(
                                metric, f"{metric}(t)"
                            )
                            ax.set_ylabel(
                                rf"$\alpha={alpha:g},\ q={q:g}$"
                                + "\n"
                                + symbol
                                + (f"\ncore={core:.2g}" if yscale == "symlog" else ""),
                                fontsize=10,
                            )
                        ax.text(
                            0.98,
                            0.93,
                            support,
                            transform=ax.transAxes,
                            ha="right",
                            va="top",
                            fontsize=7,
                            color="#666666",
                        )
                        if i == 7:
                            ax.set_xlabel("Native update t (symlog)", fontsize=9)
                scale_note = (
                    "Coefficient y scales are common across configurations and slices."
                    if metric in ("h_inferred", "m_inferred")
                    else "Y scales are shared within each parameter row."
                )
                y_note = (
                    " Symlog y: linear core = 0.001 times the maximum policy/p first-eight-step mean."
                    if yscale == "symlog"
                    else " Linear y."
                )
                footer(
                    fig,
                    "Raw means with 95% run-level t intervals; native time, no smoothing, all zero activity retained.\n"
                    "Gray: support has changed from initial n. "
                    + scale_note
                    + y_note
                    + (
                        "\nCI lower tails clipped at physical zero for display; table unchanged."
                        if yscale == "symlog"
                        else ""
                    ),
                    y=0.015,
                )
                pdf.savefig(fig)
                png = output / f"activity_atlas_{slice_name}_{metric}{tag}.png"
                _save_figure(fig, png, dpi=145)
                outputs.append(png)
                plt.close(fig)
        outputs.append(path)
    return outputs


def render(input_path, output, *, label="Observed activity", yscale="linear", atlas_only=False, metrics=("R", "V")):
    """Render native-time books/atlases and write an authenticated portable receipt.

    Returns receipt data. Input and output strings resolve against the current
    invocation directory; persisted references resolve against receipt directory.
    """
    source = resolve_path(input_path, base=Path.cwd())
    source = source / "cell_time.csv" if source.is_dir() else source
    output = Path(output).expanduser().resolve()
    if yscale not in ("linear", "symlog"):
        raise ValueError("yscale must be linear or symlog")
    source_hash = sha(source)
    code_files = [Path(__file__), Path(activity_plotting.__file__), Path(design.__file__)]
    code_hashes = source_hashes(code_files, root=REPO_ROOT)
    table = load(source)
    if not metrics or not set(metrics).issubset(table.metric):
        raise ValueError("requested metrics are absent from the saved table")
    output.mkdir(parents=True, exist_ok=True)
    # Compute references before producing files so missing cross-drive mounts fail early.
    source_ref = portable_path(source, base=output)
    cov = coverage(table)
    coverage_path = output / "time_coverage.csv"
    with atomic_path(coverage_path) as temporary:
        cov.to_csv(temporary, index=False)
    style()
    detail, pages = ([], []) if atlas_only else detail_pages(table, output, label, yscale)
    overview = atlases(table, output, label, yscale, metrics)
    if sha(source) != source_hash or source_hashes(code_files, root=REPO_ROOT) != code_hashes:
        raise ValueError("plot input or producer source changed during rendering")
    receipt = {
        "schema": "ehk-activity-time-plots-v2",
        "path_base": "receipt-directory",
        "source": source_ref,
        "source_sha256": source_hash,
        "source_code": code_hashes,
        "policy_cells": len(cov),
        "parameter_cells": len(cov[KEY[:-1]].drop_duplicates()),
        "first_step": int(table.step.min()),
        "last_step": int(table.step.max()),
        "initial_support_total": int(cov.initial_n.sum()),
        "last_support_total": int(cov.last_n.sum()),
        "policy_cells_with_changing_support": int(cov.support_changed.sum()),
        "metrics": list(metrics),
        "smoothing": "none",
        "zero_filtering": False,
        "time_axis": "native step symlog, base2, linthresh4",
        "y_scale": yscale,
        "ci_lower_tails_clipped_at_zero_for_display": yscale == "symlog",
        "symlog_y_core_rule": ".001 times maximum policy/p first-eight-step mean; R,V per parameter row; rescaled activities shared across rows",
        "uncertainty": "input 95% Student t intervals across observed runs",
        "pages": pages,
        "zero_mean_rows": int((table[table.metric.isin(metrics)]["mean"] == 0).sum()),
        "outputs": {
            portable_path(p, base=output): {"bytes": p.stat().st_size, "sha256": sha(p)}
            for p in [coverage_path] + detail + overview
        },
    }
    receipt_name = "time_plot_receipt_symlogy.json" if yscale == "symlog" else "time_plot_receipt.json"
    atomic_json(output / receipt_name, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Collection directory, cell_time CSV, or catalog reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="Observed activity")
    parser.add_argument("--yscale", choices=("linear", "symlog"), default="linear")
    parser.add_argument("--atlas-only", action="store_true")
    parser.add_argument("--metrics", nargs="+", choices=list(METRICS), default=["R", "V"])
    args = parser.parse_args(argv)
    receipt = render(
        args.input, args.output, label=args.label, yscale=args.yscale, atlas_only=args.atlas_only, metrics=args.metrics
    )
    print(json.dumps({key: value for key, value in receipt.items() if key not in ("pages", "outputs")}, indent=2))
    return receipt


if __name__ == "__main__":
    main()
