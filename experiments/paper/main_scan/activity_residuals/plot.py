"""Review figures from compact, read-only data1 analysis tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from common.settings import REPOSITORY_ROOT

GRID = np.array([0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0])
COLORS = ("#246EA6", "#D47727", "#488569", "#8A63A4")
P_SCOPES = ("kh0_p0", "kh0_p0.1", "kh0_p0.25", "kh0_p0.5")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def val(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else np.nan


def select(rows, scope, definition="mean_iw_0.6"):
    return sorted(
        (r for r in rows if r["scope"] == scope and r["definition"] == definition), key=lambda r: float(r["alpha"])
    )


def style(ax, ylabel=True):
    ax.set_xscale("log")
    ax.set_xlim(0.02, 1.2)
    ax.set_xticks([0.03, 0.05, 0.1, 0.3, 0.5, 1.0], [".03", ".05", ".1", ".3", ".5", "1"])
    ax.minorticks_off()
    ax.set_xlabel(r"Influence fraction $\alpha$")
    if ylabel:
        ax.set_ylabel("Residual boundary shift (dex)")
    ax.axhline(0, color="#747D86", ls="--", lw=1.2, zorder=1)
    ax.grid(color="#E5E9EE", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#A5ADB5")
    ax.tick_params(colors="#48535E", labelsize=9)


def points(
    ax,
    rows,
    color,
    label=None,
    offset=1.0,
    alpha_key="alpha",
    ykey="residual_dex",
    low="residual_ci_conditional_low",
    high="residual_ci_conditional_high",
    validity="joint_estimable_fraction",
):
    x = np.array([val(r, alpha_key) for r in rows]) * offset
    y = np.array([val(r, ykey) for r in rows])
    lo = np.array([val(r, low) for r in rows])
    hi = np.array([val(r, high) for r in rows])
    valid = np.isfinite(x) & np.isfinite(y)
    ax.plot(x, y, color=color, lw=1.4, alpha=0.9, label=label)
    for i in np.flatnonzero(valid):
        fill = color if val(rows[i], validity) >= 0.95 else "white"
        if np.isfinite(lo[i]) and np.isfinite(hi[i]):
            ax.plot([x[i], x[i]], [lo[i], hi[i]], color=color, lw=1, alpha=0.8)
            ax.plot([x[i] / 1.018, x[i] * 1.018], [lo[i]] * 2, color=color, lw=1)
            ax.plot([x[i] / 1.018, x[i] * 1.018], [hi[i]] * 2, color=color, lw=1)
        ax.plot(x[i], y[i], "o", ms=5, mec=color, mfc=fill, zorder=4)


def save(fig, stem, outputs, output):
    for suffix in (".png", ".pdf"):
        path = output / (stem + suffix)
        kwargs = dict(dpi=165, pil_kwargs={"optimize": True, "compress_level": 9}) if suffix == ".png" else {}
        fig.savefig(path, facecolor="white", **kwargs)
        if not (path.stat().st_size < 1024**2):
            raise ValueError("review figure exceeds the 1 MiB limit")
        outputs.append(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="data1_analysis_manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.source = resolve_path(args.source, base=Path.cwd())
    args.output = args.output.expanduser().resolve()
    receipt = json.loads(args.source.read_text())
    if receipt.get("schema") not in ("ehk-data1-main-scan-residual-v1", "ehk-data1-main-scan-residual-v2"):
        raise ValueError("unsupported data1 analysis receipt")
    inputs = {
        name: resolve_path(item["path"], base=args.source.parent, expected_sha256=item["sha256"])
        for name, item in receipt["outputs"].items()
    }
    reject_output_overlap(
        args.output, (*inputs.values(), args.source, REPOSITORY_ROOT / "src", REPOSITORY_ROOT / "experiments")
    )
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read(inputs["contrasts"])
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans", "pdf.fonttype": 42}
    )
    outputs = []
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.80, bottom=0.15, hspace=0.32, wspace=0.20)
    fig.text(
        0.09,
        0.958,
        "Pathway shifts after correcting the initial activity ratio",
        fontsize=17,
        weight="bold",
        color="#24323F",
    )
    fig.text(
        0.09,
        0.918,
        r"data1; $k_h=0$ for both policies; independent comparison at each repost probability $p$",
        fontsize=10.8,
        color="#586573",
    )
    fig.text(
        0.09,
        0.876,
        rf"$r=\log_{{10}}(q_O^*/q_S^*)-({receipt['initial_prediction_dex']:.4f})$; $q_a^*$ crosses mean $I_w=0.6$ at fixed $\alpha$",
        fontsize=11,
        color="#354657",
    )
    for i, (ax, scope, color) in enumerate(zip(axes.flat, P_SCOPES, COLORS)):
        style(ax, ylabel=i % 2 == 0)
        if i < 2:
            ax.set_xlabel("")
        p = scope.removeprefix("kh0_p")
        ax.set_title(f"({chr(97 + i)}) Repost probability p={p}", loc="left", pad=10, fontsize=11)
        for definition, ls in [("mean_iw_0.5", ":"), ("mean_iw_0.7", "-.")]:
            sub = select(rows, scope, definition)
            ax.plot(
                [val(r, "alpha") for r in sub],
                [val(r, "residual_dex") for r in sub],
                color=color,
                ls=ls,
                lw=1,
                alpha=0.5,
            )
        points(ax, select(rows, scope), color)
        ax.set_ylim(-0.48, 0.48)
    handles = [
        Line2D([], [], color="#485B6D", marker="o", label=r"Mean $I_w=0.6$; 95% bootstrap interval"),
        Line2D([], [], color="#485B6D", ls=":", alpha=0.6, label=r"Mean $I_w=0.5$"),
        Line2D([], [], color="#485B6D", ls="-.", alpha=0.6, label=r"Mean $I_w=0.7$"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.075),
        ncol=3,
        frameon=False,
        fontsize=9,
        columnspacing=2.2,
    )
    fig.text(
        0.09,
        0.047,
        "Negative residual: the Opinion boundary is lower than the initial-ratio prediction. "
        "Filled markers: >=95% estimable bootstrap draws.",
        fontsize=9,
        color="#586573",
    )
    fig.text(
        0.09,
        0.022,
        f"12 runs per policy / p / grid cell; {receipt['bootstrap']['replicates']:,} independent bootstrap draws. "
        "Log-grid interpolation; intervals exclude interpolation and calibration uncertainty.",
        fontsize=8.8,
        color="#586573",
    )
    save(fig, "data1_residual_by_repost", outputs, args.output)

    # Mixture comparison is kept separate from the same-history, same-p result.
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    fig.subplots_adjust(left=0.12, right=0.965, top=0.76, bottom=0.20)
    fig.text(0.12, 0.935, "Pooling history changes the apparent residual", fontsize=16, weight="bold", color="#24323F")
    fig.text(
        0.12, 0.88, "data1; repost probabilities pooled with their original equal weights", fontsize=10, color="#586573"
    )
    style(ax)
    points(
        ax,
        select(rows, "pooled_original_design"),
        "#8A63A4",
        r"Original pooling: S $k_h=0$; O $k_h=0,2,6$",
        offset=0.98,
    )
    points(ax, select(rows, "kh0_all_p"), "#246EA6", r"Both policies $k_h=0$", offset=1.02)
    ax.set_ylim(-0.4, 0.4)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(
        0.12,
        0.105,
        r"Mean $I_w=0.6$ boundary; same initial-ratio correction as the four-panel figure.",
        fontsize=9,
        color="#586573",
    )
    fig.text(
        0.12,
        0.06,
        "95% independent-run bootstrap intervals; fixed history/repost mixture weights. "
        "Small horizontal offsets separate intervals.",
        fontsize=8.5,
        color="#586573",
    )
    save(fig, "data1_history_pooling", outputs, args.output)

    matched = read(inputs["matched_activity"])
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.80, bottom=0.15, hspace=0.32, wspace=0.20)
    fig.text(
        0.09, 0.958, "Pathway boundaries after matching both initial rates", fontsize=17, weight="bold", color="#24323F"
    )
    fig.text(
        0.09,
        0.913,
        rf"$\alpha_O={receipt['matched_initial_activity']['alpha_factor']:.4f}\,\alpha_S$, $q_O={receipt['matched_initial_activity']['q_factor']:.4f}\,q_S$ gives equal initial $V$ and $R$ in expectation",
        fontsize=11,
        color="#354657",
    )
    fig.text(
        0.09,
        0.869,
        r"Residual $=\log_{10}[q_O^*(\alpha_O)/(q_S^*(\alpha_S)h_S/h_O)]$; mean $I_w=0.6$; both $k_h=0$",
        fontsize=10.5,
        color="#586573",
    )
    for i, (ax, scope, color) in enumerate(zip(axes.flat, P_SCOPES, COLORS)):
        sub = sorted(
            (r for r in matched if r["scope"] == scope and r["definition"] == "mean_iw_0.6"),
            key=lambda r: val(r, "alpha_structure"),
        )
        style(ax, ylabel=i % 2 == 0)
        points(
            ax,
            sub,
            color,
            alpha_key="alpha_structure",
            ykey="log_q_residual",
            low="log_q_residual_ci_conditional_low",
            high="log_q_residual_ci_conditional_high",
        )
        ax.set_xlim(0.023, 0.38)
        ax.set_xticks([0.03, 0.05, 0.1, 0.3], [".03", ".05", ".1", ".3"])
        ax.set_xlabel(r"Structure influence fraction $\alpha_S$" if i >= 2 else "")
        ax.set_ylim(-0.48, 0.48)
        ax.set_title(
            f"({chr(97 + i)}) Repost probability p={scope.removeprefix('kh0_p')}", loc="left", pad=10, fontsize=11
        )
    fig.text(
        0.09,
        0.091,
        "Existing-grid diagnostic: log interpolation in q and then alpha; "
        "these are not new simulations at the matched parameters.",
        fontsize=9.2,
        color="#586573",
    )
    fig.text(
        0.09,
        0.055,
        "95% bootstrap intervals conditional on estimable crossings. "
        "Hollow markers: <95% estimable draws; interpolation and calibration uncertainty excluded.",
        fontsize=8.8,
        color="#586573",
    )
    save(fig, "data1_matched_initial_rates", outputs, args.output)

    manifest = dict(
        schema="ehk-data1-residual-figures-v2",
        path_base="manifest-directory",
        source=dict(
            path=portable_path(args.source, base=args.output),
            sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        ),
        source_code_sha256=source_hashes([Path(__file__)], root=REPOSITORY_ROOT),
        outputs={
            portable_path(p, base=args.output): dict(
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size
            )
            for p in outputs
        },
    )
    (args.output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
