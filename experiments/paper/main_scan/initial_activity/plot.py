"""Render the initial EHK activity comparison without fitting the approximation.

One rendering function produces the 4-by-3 overview and the three enlarged
4-panel column figures.  Analytical lines join evaluated design points;
native Go measurements are markers with initialization-level 95% intervals.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from common.settings import REPOSITORY_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, ScalarFormatter

HERE = Path(__file__).resolve().parent
METRICS = ("h", "m", "R", "V")
POLICIES = ("StructureM9", "OpinionM9")
COLORS = {"StructureM9": "#246EA6", "OpinionM9": "#D47727"}
STYLES = ("--", "-", "-.")
MARKERS = ("o", "s", "^")
Y_LABELS = {
    "h": "$h_a$\nEligibility coefficient",
    "m": "$m_a$\nUnscaled absolute opinion shift",
    "R": "$R_a(0)$\nCompleted rewires / agent",
    "V": "$V_a(0)$\nAbsolute opinion shift / agent",
}
COLUMNS = {
    "epsilon": {
        "stem": "confidence",
        "title": "Confidence radius",
        "fixed": r"$\alpha=q=0.05$",
        "xlabel": r"Confidence radius $\epsilon$",
        "legend_title": r"Exposure lists $(k_N,k_R)$",
        "scale_labels": ("(6, 4)", "(15, 10)", "(30, 20)"),
        "ticks": (0.1, 0.2, 0.3, 0.45, 0.6, 0.8),
        "ticklabels": ("0.1", "0.2", "0.3", "0.45", "0.6", "0.8"),
    },
    "rate_ratio": {
        "stem": "rate_ratio",
        "title": "Relative influence / rewiring rates",
        "fixed": r"$\epsilon=0.45;\ (k_N,k_R)=(15,10)$",
        "xlabel": r"Relative rate $r=q/\alpha$",
        "legend_title": r"Rate scale $s=\sqrt{\alpha q}$",
        "scale_labels": ("0.025", "0.05", "0.1"),
        "ticks": (0.25, 0.5, 1.0, 2.0, 4.0),
        "ticklabels": (r"$1/4$", r"$1/2$", "1", "2", "4"),
    },
    "exposure_ratio": {
        "stem": "exposure_ratio",
        "title": "Followee / recommendation exposure",
        "fixed": r"$\epsilon=0.45;\ \alpha=q=0.05$",
        "xlabel": r"Exposure ratio $\gamma=k_N/k_R$",
        "legend_title": r"Total budget $B=k_N+k_R$",
        "scale_labels": ("12", "24", "48"),
        "ticks": (1 / 3, 0.5, 1.0, 2.0, 3.0),
        "ticklabels": (r"$1/3$", r"$1/2$", "1", "2", "3"),
    },
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_summary(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("summary is empty")
    integers = ("scale", "k_r", "n", "ranked", "exploration", "repeats", "agent_updates")
    real = ("x", "epsilon", "k_n", "alpha", "q", "estimate", "mean", "sd_between_initials", "ci_low", "ci_high")
    keys = set()
    for row in rows:
        for field in integers:
            row[field] = int(row[field])
        for field in real:
            row[field] = float(row[field])
            if not math.isfinite(row[field]):
                raise ValueError(f"nonfinite {field}: {row}")
        identity = tuple(row[key] for key in ("column", "scale", "x", "policy", "metric"))
        if identity in keys:
            raise ValueError(f"duplicate plot row: {identity}")
        keys.add(identity)
        if row["ci_low"] > row["mean"] or row["ci_high"] < row["mean"]:
            raise ValueError(f"interval does not contain its point estimate: {identity}")
    for column, settings in COLUMNS.items():
        for metric in METRICS:
            for policy in POLICIES:
                for scale in range(3):
                    subset = [
                        row
                        for row in rows
                        if row["column"] == column
                        and row["metric"] == metric
                        and row["policy"] == policy
                        and row["scale"] == scale
                    ]
                    actual = sorted(row["x"] for row in subset)
                    expected = sorted(settings["ticks"])
                    if len(actual) != len(expected) or not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
                        raise ValueError(f"incomplete design: {column}, {metric}, {policy}, {scale}")
    return rows


def _panel(ax, rows: list[dict], column: str, metric: str, letter: str, first_column: bool) -> None:
    settings = COLUMNS[column]
    scales = (1,) if column == "rate_ratio" and metric in ("h", "m") else range(3)
    visible = []
    for scale in scales:
        for policy in POLICIES:
            selected = sorted(
                (
                    row
                    for row in rows
                    if row["column"] == column
                    and row["metric"] == metric
                    and row["policy"] == policy
                    and row["scale"] == scale
                ),
                key=lambda row: row["x"],
            )
            visible.extend(selected)
            x = np.array([row["x"] for row in selected])
            approximation = np.array([row["estimate"] for row in selected])
            mean = np.array([row["mean"] for row in selected])
            lower = mean - np.array([row["ci_low"] for row in selected])
            upper = np.array([row["ci_high"] for row in selected]) - mean
            ax.plot(
                x,
                approximation,
                color=COLORS[policy],
                linestyle=STYLES[scale],
                linewidth=1.65,
                zorder=2,
                solid_capstyle="round",
            )
            ax.errorbar(
                x,
                mean,
                yerr=np.vstack([lower, upper]),
                fmt=MARKERS[scale],
                linestyle="none",
                color=COLORS[policy],
                markerfacecolor="white",
                markeredgewidth=1.1,
                markersize=4.5,
                capsize=2.1,
                capthick=0.85,
                elinewidth=0.9,
                zorder=4,
            )

    ax.set_title(f"({letter})", loc="left", fontsize=11, fontweight="bold", pad=7)
    if column == "rate_ratio" and metric in ("h", "m"):
        ax.text(
            1,
            1.025,
            r"$s=0.05$ shown; overlapping scales, unpooled",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.2,
            color="#61666D",
        )
    if first_column:
        ax.set_ylabel(Y_LABELS[metric], fontsize=10, labelpad=10)
    if metric == "V":
        ax.set_xlabel(settings["xlabel"], fontsize=10, labelpad=8)

    ticks = settings["ticks"]
    if column != "epsilon":
        ax.set_xscale("log", base=2)
        ax.set_xlim(min(ticks) / 1.14, max(ticks) * 1.14)
    else:
        ax.set_xlim(min(ticks) - 0.028, max(ticks) + 0.028)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels(settings["ticklabels"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 4))
    formatter.set_useOffset(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.get_offset_text().set_fontsize(8)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=8.7, length=3.2, width=0.7, color="#7A818A")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8D949D")
        ax.spines[side].set_linewidth(0.7)
    extrema = [value for row in visible for value in (row["estimate"], row["ci_low"], row["ci_high"])]
    low, high = min(extrema), max(extrema)
    if metric == "h":
        pad = max(high - low, 0.025) * 0.075
        ax.set_ylim(max(0, low - pad), min(1.015, high + pad))
    else:
        ax.set_ylim(0, max(high * 1.09, 1e-8))


def render(rows: list[dict], columns: tuple[str, ...], output: Path, dpi: int) -> dict:
    "Shared compositor for both the overview and enlarged column figures."

    single = len(columns) == 1
    size = (6.8, 13.1) if single else (17.2, 14.5)
    fig, axes = plt.subplots(4, len(columns), figsize=size, squeeze=False)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(
        left=0.15 if single else 0.075,
        right=0.975 if single else 0.985,
        bottom=0.12 if single else 0.085,
        top=0.785 if single else 0.82,
        hspace=0.34,
        wspace=0.28,
    )
    fig.suptitle(
        "Initial activity: approximation vs native Go"
        if single
        else "Initial activity: analytical approximation and native Go",
        x=0.075 if not single else 0.11,
        y=0.985,
        ha="left",
        fontsize=15 if single else 19,
        fontweight="bold",
        color="#1F2933",
    )
    subtitle = (
        (r"ER; $N=500$; iid Uniform$[-1,1]$ opinions" + "\n" + "First opportunity only; no history or reposting")
        if single
        else (r"ER network; $N=500$; iid Uniform$[-1,1]$ opinions; first opportunity only; no history or reposting")
    )
    fig.text(
        0.075 if not single else 0.11,
        0.965 if single else 0.958,
        subtitle,
        fontsize=8.6 if single else 10.5,
        color="#59636F",
        linespacing=1.6,
        va="top" if single else "baseline",
    )
    global_handles = [
        Line2D([], [], color=COLORS["StructureM9"], linewidth=2, label="StructureM9"),
        Line2D([], [], color=COLORS["OpinionM9"], linewidth=2, label="OpinionM9"),
        Line2D([], [], color="#30363D", linewidth=1.6, label="Approximation (line)"),
        Line2D(
            [],
            [],
            color="#30363D",
            marker="o",
            markerfacecolor="white",
            linestyle="none",
            markersize=4.8,
            label="Go mean and 95% CI",
        ),
    ]
    fig.legend(
        handles=global_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.934 if single else 0.941),
        ncol=2 if single else 4,
        frameon=False,
        fontsize=8.5 if single else 10,
        handlelength=2.1,
        columnspacing=1.8,
        labelspacing=0.7,
    )

    for col, column in enumerate(columns):
        settings = COLUMNS[column]
        for row, metric in enumerate(METRICS):
            _panel(axes[row, col], rows, column, metric, chr(ord("a") + row * len(columns) + col), col == 0)
        position = axes[0, col].get_position()
        center = (position.x0 + position.x1) / 2
        title_y = 0.872 if single else 0.903
        fixed_y = 0.853 if single else 0.884
        legend_y = 0.838 if single else 0.869
        fig.text(center, title_y, settings["title"], ha="center", fontsize=11.6, fontweight="bold", color="#26323F")
        fig.text(center, fixed_y, settings["fixed"], ha="center", fontsize=9.3, color="#59636F")
        handles = [
            Line2D(
                [],
                [],
                color="#4B5563",
                linewidth=1.45,
                linestyle=STYLES[scale],
                marker=MARKERS[scale],
                markerfacecolor="white",
                markersize=4.1,
                label=settings["scale_labels"][scale],
            )
            for scale in range(3)
        ]
        fig.legend(
            handles=handles,
            title=settings["legend_title"],
            loc="upper center",
            bbox_to_anchor=(center, legend_y),
            ncol=3,
            frameon=False,
            fontsize=8.5,
            title_fontsize=8.5,
            handlelength=2.4,
            handletextpad=0.5,
            columnspacing=1.2,
            labelspacing=0.45,
        )

    repeats = sorted({row["repeats"] for row in rows})
    repeat_label = str(repeats[0]) if len(repeats) == 1 else "/".join(map(str, repeats))
    if single:
        footnote = (
            "Lines join evaluated design points of an unfitted initial-state approximation.\n"
            f"Go bars: 95% Student-t intervals over {repeat_label} initialization-level means.\n"
            "Poisson ER; point-ranked Opinion slots; mean-count folded-normal motion."
        )
        if columns[0] == "rate_ratio":
            footnote += "\nCoefficient rows show s = 0.05 only; coincident scales are not pooled."
    else:
        footnote = (
            "Lines join evaluated design points: Poisson ER eligibility and mean-count folded-normal motion; ranked Opinion slots are idealized at the receiver.\n"
            f"Go bars: 95% Student-t intervals over {repeat_label} initialization-level means. Rate-column h and m show s = 0.05 only: identical scales are not pooled."
        )
    fig.text(
        0.11 if single else 0.075,
        0.027,
        footnote,
        ha="left",
        va="bottom",
        fontsize=7.5 if single else 8.7,
        linespacing=1.55,
        color="#59636F",
    )

    png, pdf = output.with_suffix(".png"), output.with_suffix(".pdf")
    png.parent.mkdir(parents=True, exist_ok=True)
    actual_dpi = dpi
    while True:
        fig.savefig(png, dpi=actual_dpi, facecolor="white", pil_kwargs={"compress_level": 9, "optimize": True})
        if png.stat().st_size <= 1024 * 1024 or actual_dpi <= 100:
            break
        actual_dpi -= 15
    fig.savefig(
        pdf, facecolor="white", metadata={"Title": "Initial EHK activity comparison", "Creator": "plot.py / Matplotlib"}
    )
    plt.close(fig)
    if max(png.stat().st_size, pdf.stat().st_size) > 1024 * 1024:
        raise ValueError(f"figure exceeds artifact size limit: {output}")
    return dict(
        columns=list(columns),
        png=png.name,
        pdf=pdf.name,
        png_dpi=actual_dpi,
        files={
            portable_path(path, base=output.parent): {"sha256": sha(path), "bytes": path.stat().st_size}
            for path in (png, pdf)
        },
    )


def write_report(rows: list[dict], target: Path) -> None:
    default = [
        row for row in rows if row["column"] == "epsilon" and row["scale"] == 1 and math.isclose(row["epsilon"], 0.45)
    ]
    if len(default) != 8:
        raise ValueError("default-parameter report requires exactly eight rows")
    by_key = {(row["policy"], row["metric"]): row for row in default}
    lines = [
        "# Initial EHK activity: approximation and native first-step measurements",
        "",
        "The original Go generator supplies directed ER networks and independent uniform opinions on [-1,1]. "
        "Each run performs exactly one synchronous opportunity. Graphs, opinion arrays and exposure lists are not persisted.",
        "",
        "## Estimators and comparison",
        "",
        "- `h`: completion-eligibility coefficient before the q draw. Initial posts are original posts; eligible recommendation authors are new follow targets.",
        "- `m`: absolute displacement to the mean of all concordant initial exposures, before multiplication by alpha; an empty concordant list contributes zero.",
        "- `R(0)`: actual completed replacements per agent, read from committed Go graph changes.",
        "- `V(0)`: actual absolute opinion displacement per agent after the first update.",
        "- Means and 95% Student-t intervals use independent initialization-level summaries, not individual agents as independent repeats.",
        "",
        "The approximation is not fitted to the measurements. It uses Poisson ER eligibility, "
        "point-ranked Opinion recommendations at the receiver, mean concordant counts and a folded-normal approximation to list-average motion. "
        "It omits finite candidate/ranking width, the actual noise response, duplicate exposure and random-denominator effects.",
        "",
        "**Relative difference is `Go mean / approximation - 1`.** Positive values mean Go is larger. "
        "This is an approximation discrepancy, not an intervention effect or a significance test.",
        "",
        "## Default parameters",
        "",
        "N = 500; epsilon = 0.45; expected k_N = 15; k_R = 10; alpha = q = 0.05; "
        "recommendation noise standard deviation = 0.1; M9 exploration fraction = 0.1; no history or reposting. "
        "The following rows use only the epsilon-sweep middle scale, avoiding duplicate default cells.",
        "",
        "| Algorithm | Quantity | Approximation | Go mean | 95% initialization interval | Relative difference |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for policy in POLICIES:
        for metric in METRICS:
            row = by_key[policy, metric]
            relative = row["mean"] / row["estimate"] - 1 if row["estimate"] else math.nan
            lines.append(
                f"| {policy} | {metric} | {row['estimate']:.7g} | {row['mean']:.7g} | "
                f"[{row['ci_low']:.7g}, {row['ci_high']:.7g}] | {relative:+.2%} |"
            )
    lines += [
        "",
        "## Largest discrepancies across the design",
        "",
        "Duplicate parameter cells appearing in more than one plotted column are counted once. "
        "The table selects the largest absolute relative difference for each algorithm and quantity; "
        "it does not select or refit an analytical model.",
        "",
        "| Algorithm | Quantity | Largest relative difference | epsilon | k_N | k_R | alpha | q |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    deduplicated = {}
    for row in rows:
        identity = tuple(row[key] for key in ("epsilon", "k_n", "k_r", "alpha", "q", "policy", "metric"))
        deduplicated.setdefault(identity, row)
    for policy in POLICIES:
        for metric in METRICS:
            candidates = [
                row
                for row in deduplicated.values()
                if row["policy"] == policy and row["metric"] == metric and row["estimate"] > 0
            ]
            row = max(candidates, key=lambda r: abs(r["mean"] / r["estimate"] - 1))
            relative = row["mean"] / row["estimate"] - 1
            lines.append(
                f"| {policy} | {metric} | {relative:+.2%} | {row['epsilon']:g} | "
                f"{row['k_n']:g} | {row['k_r']} | {row['alpha']:g} | {row['q']:g} |"
            )
    lines += ["", "## Interpretation of approximation errors", ""]
    default_motion = []
    for policy in POLICIES:
        row = by_key[policy, "m"]
        default_motion.append(f"{policy}: {row['mean'] / row['estimate'] - 1:+.2%}")
    lines += [
        "The default-parameter absolute-displacement approximation is close to the Go mean ("
        + "; ".join(default_motion)
        + "). "
        "This local agreement does not establish accuracy over the full design.",
        "",
    ]
    for policy in POLICIES:
        candidates = [
            row
            for row in deduplicated.values()
            if row["policy"] == policy and row["metric"] == "m" and row["estimate"] > 0
        ]
        row = max(candidates, key=lambda r: abs(r["mean"] / r["estimate"] - 1))
        lines += [
            f"For {policy}, the largest m discrepancy occurs at epsilon = {row['epsilon']:g}, "
            f"k_N = {row['k_n']:g}, k_R = {row['k_r']}: approximation {row['estimate']:.7g}, "
            f"Go {row['mean']:.7g}, relative difference {row['mean'] / row['estimate'] - 1:+.2%}.",
            "",
        ]
    lines += [
        "The Opinion discrepancy at a relatively large total exposure budget shows that errors cannot be described solely as a low-total-budget effect. "
        "Finite ranked-list width, the receiver-noise response and confidence filtering are omitted from the point-ranked approximation. "
        "Sparse concordant lists, empty-list events and random denominators can also matter, particularly for the normal/mean-count approximation. "
        "The present comparison identifies approximation failures; it does not isolate a unique cause for each residual. "
        "All measured deviations remain visible in the figures, and no parameters are refitted.",
        "",
        "## Figure conventions",
        "",
        "- Rows: h, m, R(0), V(0). Columns: confidence radius, relative rate q/alpha, exposure ratio k_N/k_R.",
        "- Blue/orange identify StructureM9/OpinionM9. Three line styles and marker shapes identify the separately specified absolute scales in each column.",
        "- Lines join analytical estimates at the evaluated design points. Go observations are unconnected markers with initialization-level intervals.",
        "- Ratio axes are logarithmic. Exposure-ratio curves use the actual integer list budgets and M9 slot allocations; there is no smoothing or continuous-slot interpolation.",
        "- In the rate column, h and m are identical across rates and absolute rate scales. Only the middle scale s = 0.05 is drawn; observations are not pooled.",
        "- h axes are locally ranged so saturation differences remain visible. Other quantity axes start at zero.",
        "",
        "The main and enlarged column views use the same renderer and input summary. "
        "Full source, seed and validation identities are retained in the neighboring provenance and validation files.",
        "",
    ]
    target.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    if args.dpi < 100:
        parser.error("use at least 100 dpi")
    args.input = resolve_path(args.input, base=Path.cwd())
    args.output_dir = args.output_dir.expanduser().resolve()
    reject_output_overlap(args.output_dir, (args.input, REPOSITORY_ROOT / "src", REPOSITORY_ROOT / "experiments"))
    rows = load_summary(args.input)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
            "savefig.facecolor": "white",
        }
    )
    outputs = [render(rows, tuple(COLUMNS), args.output_dir / "initial_activity_12panels", args.dpi)]
    for column, settings in COLUMNS.items():
        outputs.append(render(rows, (column,), args.output_dir / f"initial_activity_{settings['stem']}", args.dpi))
    report = args.output_dir / "REPORT.md"
    write_report(rows, report)
    manifest = dict(
        schema="ehk-initial-activity-figures-v2",
        path_base="manifest-directory",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        source_code_sha256=source_hashes([HERE / "plot.py"], root=REPOSITORY_ROOT),
        matplotlib=matplotlib.__version__,
        input=dict(path=portable_path(args.input, base=args.output_dir), sha256=sha(args.input)),
        outputs=outputs,
        report=dict(path=portable_path(report, base=args.output_dir), sha256=sha(report)),
        rate_coefficient_display="middle absolute rate scale only; coincident observations not pooled",
        analytical_fitting=False,
        measurement_connections=False,
        exposure_smoothing=False,
        visual_inspection="not performed by renderer; inspect exported figures",
    )
    (args.output_dir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(outputs=outputs, report=str(report)), indent=2))


if __name__ == "__main__":
    main()
