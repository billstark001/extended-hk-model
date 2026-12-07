"""Analytical first-step R, V and log10(R/V) on the alpha-q plane.

Only the previously validated leading analytical coefficients are used. No Go
run or empirical calibration is performed, and no dense grid is persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

from common.io.paths import reject_output_overlap
from common.io.references import portable_path, source_hashes
from common.settings import REPOSITORY_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from experiments.paper.main_scan.initial_activity.analytic import Parameters, global_estimates

HERE = Path(__file__).resolve().parent
POLICIES = ("StructureM9", "OpinionM9")
COLORS = {"StructureM9": "#246EA6", "OpinionM9": "#D47727"}
STYLES = {"StructureM9": "solid", "OpinionM9": "dashed"}
RATE_LEVELS = (0.01, 0.03, 0.1, 0.3)
MOTION_LEVELS = (0.001, 0.003, 0.01, 0.03)
LOG_RATIO_LEVELS = (-0.5, 0.0, 1.0, 2.0, 3.0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_locations(kind, levels, coefficients, policy, lower, upper):
    "Separate labels on coincident R contours without moving any contour."
    h, m = coefficients["h"], coefficients["m"]
    if kind == "R":
        alpha = 0.014 if policy == "StructureM9" else 0.35
        return [(alpha, level / h) for level in levels]
    if kind == "V":
        q = 0.014 if policy == "StructureM9" else 0.35
        return [(level / m, q) for level in levels]
    fraction = 0.27 if policy == "StructureM9" else 0.73
    locations = []
    for level in levels:
        slope = 10**level * m / h
        start = max(lower, lower / slope)
        stop = min(upper, upper / slope)
        alpha = math.exp((1 - fraction) * math.log(start) + fraction * math.log(stop))
        locations.append((alpha, slope * alpha))
    return locations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output figure stem (PNG/PDF and receipt)")
    parser.add_argument("--minimum", type=float, default=0.005)
    parser.add_argument("--maximum", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 < args.minimum < args.maximum <= 1:
        parser.error("require 0 < minimum < maximum <= 1")
    # Label locations and shared contour levels are chosen for the manuscript
    # scan window. Keep this renderer's supported domain explicit.
    if args.minimum != 0.005 or args.maximum != 1:
        parser.error("this figure uses the fixed manuscript scan range [.005, 1]")
    args.output = args.output.expanduser().resolve()
    reject_output_overlap(args.output.parent, (REPOSITORY_ROOT / "src", REPOSITORY_ROOT / "experiments"))
    p = Parameters(epsilon=0.45, k_n=15, k_r=10, alpha=1.0, q=1.0)
    coefficients = {policy: global_estimates(policy, p, intervals=4000) for policy in POLICIES}
    values = np.geomspace(args.minimum, args.maximum, 401)
    alpha, q = np.meshgrid(values, values)
    fields = {}
    for policy, c in coefficients.items():
        r, v = q * c["h"], alpha * c["m"]
        log_ratio = np.log10(r) - np.log10(v)
        independent = np.log10(q / alpha) + math.log10(c["h"] / c["m"])
        if not (np.max(np.abs(log_ratio - independent)) < 2e-15):
            raise ValueError("analytical log(R/V) violates the coefficient identity")
        if not (np.max(np.abs(np.diff(r, axis=1))) == 0):
            raise ValueError("analytical rewiring rate depends on alpha")
        if not (np.max(np.abs(np.diff(v, axis=0))) == 0):
            raise ValueError("analytical opinion change depends on q")
        fields[policy] = dict(R=r, V=v, log_ratio=log_ratio)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 6.4))
    fig.subplots_adjust(left=0.057, right=0.985, bottom=0.205, top=0.775, wspace=0.255)
    fig.patch.set_facecolor("white")
    fig.text(
        0.057,
        0.955,
        "Initial activity on the influence-rewiring parameter plane",
        fontsize=18,
        fontweight="bold",
        color="#1F2933",
    )
    fig.text(
        0.057,
        0.905,
        r"Analytical initial-step means; $\epsilon=0.45$, $(k_N,k_R)=(15,10)$; ER network and uniform initial opinions",
        fontsize=10.2,
        color="#59636F",
    )
    handles = [
        Line2D([], [], color=COLORS[policy], linestyle=STYLES[policy], linewidth=2, label=policy) for policy in POLICIES
    ]
    handles.append(Line2D([], [], color="#A1A6AD", linestyle=":", linewidth=1.2, label=r"Reference $q=\alpha$"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.87),
        ncol=3,
        frameon=False,
        handlelength=3.0,
        columnspacing=2.6,
    )
    panels = (
        ("R", RATE_LEVELS, r"(a) $R(0)=q\,h_a$"),
        ("V", MOTION_LEVELS, r"(b) $V(0)=\alpha\,m_a$"),
        ("log_ratio", LOG_RATIO_LEVELS, r"(c) $\log_{10}[R(0)/V(0)]$"),
    )
    ticks = (0.005, 0.01, 0.05, 0.1, 0.5, 1.0)
    ticklabels = ("0.005", "0.01", "0.05", "0.1", "0.5", "1")
    for ax, (kind, levels, title) in zip(axes, panels):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(args.minimum, args.maximum)
        ax.set_ylim(args.minimum, args.maximum)
        ax.set_aspect("equal", adjustable="box")
        ax.plot(values, values, color="#A1A6AD", linestyle=":", linewidth=0.9, zorder=1)
        for policy in POLICIES:
            widths = [2.25 if kind == "log_ratio" and level == 0 else 1.35 for level in levels]
            cs = ax.contour(
                alpha,
                q,
                fields[policy][kind],
                levels=levels,
                colors=COLORS[policy],
                linestyles=STYLES[policy],
                linewidths=widths,
                zorder=2,
            )
            texts = ax.clabel(
                cs,
                levels=levels,
                fmt="%g",
                inline=True,
                inline_spacing=5,
                fontsize=8.5,
                manual=label_locations(kind, levels, coefficients[policy], policy, args.minimum, args.maximum),
            )
            # Rotation is useful on diagonals; horizontal V labels are easier
            # to compare across the two vertical contour families.
            if kind == "V":
                for text in texts:
                    text.set_rotation(0)
        ax.set_title(title, fontsize=12, loc="left", pad=12)
        ax.set_xlabel(r"Influence fraction $\alpha$", labelpad=9)
        ax.set_ylabel(r"Rewiring probability $q$", labelpad=8)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_minor_locator(NullLocator())
        ax.set_xticklabels(ticklabels)
        ax.set_yticklabels(ticklabels)
        ax.tick_params(labelsize=8.5, length=3.2, width=0.7, colors="#45505B")
        ax.grid(color="#E8EBEF", linewidth=0.55, zorder=0)
        for spine in ax.spines.values():
            spine.set_color("#A3AAB3")
            spine.set_linewidth(0.7)
    axes[0].text(
        0.04,
        0.04,
        "The two contour families nearly coincide",
        transform=axes[0].transAxes,
        fontsize=8.1,
        color="#59636F",
    )
    fig.text(
        0.057,
        0.103,
        r"Coefficients: StructureM9 $h=0.98767$, $m=0.08988$; OpinionM9 $h=0.99982$, $m=0.03972$.",
        fontsize=9.3,
        color="#45505B",
    )
    fig.text(
        0.057,
        0.057,
        r"Contour labels give $R$, $V$, and $\log_{10}(R/V)$, respectively. Thicker contours in (c): $R/V=1$. "
        r"$R$: rewires/user; $V$: opinion units/user.",
        fontsize=9,
        color="#59636F",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = args.output.with_suffix(".png"), args.output.with_suffix(".pdf")
    fig.savefig(png, dpi=175, facecolor="white", pil_kwargs={"compress_level": 9, "optimize": True})
    fig.savefig(pdf, facecolor="white", metadata={"Title": "Analytical initial activity: alpha-q contours"})
    plt.close(fig)
    if not (png.stat().st_size < 1024**2 and pdf.stat().st_size < 1024**2):
        raise ValueError("review figure exceeds the 1 MiB limit")
    shift = math.log10(
        (coefficients["OpinionM9"]["h"] / coefficients["OpinionM9"]["m"])
        / (coefficients["StructureM9"]["h"] / coefficients["StructureM9"]["m"])
    )
    c_s, c_o = coefficients["StructureM9"], coefficients["OpinionM9"]
    if not (np.max(np.abs((fields["OpinionM9"]["log_ratio"] - fields["StructureM9"]["log_ratio"]) - shift)) < 2e-15):
        raise ValueError("analytical algorithm shift is inconsistent with the coefficients")
    manifest = dict(
        schema="ehk-initial-activity-rate-plane-v2",
        path_base="manifest-directory",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=source_hashes([HERE / name for name in ("analytic.py", "rate_plane.py")], root=REPOSITORY_ROOT),
        coefficients={policy: {key: value[key] for key in ("h", "m")} for policy, value in coefficients.items()},
        alpha_range=[args.minimum, args.maximum],
        q_range=[args.minimum, args.maximum],
        grid_points_per_axis=len(values),
        epsilon=0.45,
        k_n=15,
        k_r=10,
        contour_levels=dict(R=RATE_LEVELS, V=MOTION_LEVELS, log_ratio=LOG_RATIO_LEVELS),
        analytical_only=True,
        empirical_fitting=False,
        dense_grid_persisted=False,
        diagnostic=dict(
            R_independent_of_alpha=True,
            V_independent_of_q=True,
            log_ratio_identity_verified=True,
            algorithm_log_ratio_offset=shift,
            ratio_on_equal_parameters={policy: c["h"] / c["m"] for policy, c in coefficients.items()},
            R_equals_V_slope={policy: c["m"] / c["h"] for policy, c in coefficients.items()},
            opinion_to_structure_ratio_factor=10**shift,
            opinion_to_structure_V_contour_alpha_factor=c_s["m"] / c_o["m"],
        ),
        outputs={
            portable_path(path, base=args.output.parent): dict(sha256=sha(path), bytes=path.stat().st_size)
            for path in (png, pdf)
        },
    )
    (args.output.parent / "rate_plane_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
