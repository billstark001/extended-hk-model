"""One rendering implementation for the revision figures, exclusively from local CSV."""

import inspect
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullFormatter

from common.io.json import atomic_json, sha
from common.plotting import setup_paper_params
from common.plotting.figures import save
from common.runtime.failures import ProtocolError

from .bundle import Bundle, csv_rows
from .design import is_smoke, topics
from .figure_style import COLORS, LABELS, RULES, matches
from .protocol import KERNELS
from .selected_figures import render as render_selected


class Analysis:
    def __init__(self, directory):
        self.bundle = Bundle(directory)
        self.root, self.plan = self.bundle.root, self.bundle.plan
        self.manifest = json.loads((self.root / "analysis_manifest.json").read_text())
        if self.manifest["plan_fingerprint"] != self.plan["plan_fingerprint"] or self.manifest[
            "data_manifest_sha256"
        ] != sha(self.root / "data_manifest.json"):
            raise ProtocolError("analysis and observations manifests differ")
        report = json.loads((self.root / "report.json").read_text())
        if self.manifest.get("report_sha256") and self.manifest["report_sha256"] != sha(self.root / "report.json"):
            raise ProtocolError("analysis report changed")
        if report["missing"] or report["completed"] != report["planned"]:
            raise ValueError("publication plots require complete selected-task coverage")
        self._tables: dict[str, str] = {}
        for name, digest in self.manifest["tables"].items():
            portable = name.replace("\\", "/")
            parts = portable.split("/")
            if len(parts) < 2 or parts[0] != "tables" or any(part in ("", ".", "..") for part in parts):
                raise ProtocolError("analysis table escapes CSV bundle")
            if portable in self._tables:
                raise ProtocolError("duplicate analysis table path aliases")
            self._tables[portable] = digest
        self.cache, self.used = {}, {}

    def rows(self, name, epsilon):
        key = (name, epsilon)
        if key not in self.cache:
            relative = "tables/" + name
            if relative not in self._tables:
                raise FileNotFoundError(
                    f"missing analysis table {name}; rerun analyze to compute the required artifact"
                )
            path = self.root / relative
            if not path.resolve().is_relative_to(self.root):
                raise ProtocolError("analysis table escapes CSV bundle")
            if relative not in self.used:
                digest = sha(path)
                if digest != self._tables[relative]:
                    raise ProtocolError(f"analysis table changed: {relative}")
                self.used[relative] = digest
            self.cache[key] = read_table(path, epsilon)
        return self.cache[key]

    def has(self, name):
        return "tables/" + name in self._tables


def read_table(path, epsilon=None):
    rows = []
    for row in csv_rows(path):
        if epsilon is not None and "epsilon" in row and float(row["epsilon"]) != epsilon:
            continue
        parsed = {}
        for k, v in row.items():
            try:
                parsed[k] = float(v) if v != "" else np.nan
            except ValueError:
                parsed[k] = v
        rows.append(parsed)
    return rows


def condition_legend():
    return [
        Line2D([], [], color=COLORS[i], ls=ls, label=f"{LABELS[i]} / {'HK' if rule == 'hk' else 'Deffuant'}")
        for i in (0, 2)
        for rule, ls in zip(RULES, ("-", "--"))
    ]


def kernel_legend():
    return [Line2D([], [], color=c, label=label) for c, label in zip(COLORS, LABELS)]


def decorate(axes, *, panel_labels=None):
    for i, ax in enumerate(np.asarray(axes, dtype=object).flat):
        title = ax.get_title()
        ax.set_title("")
        panel_label = panel_labels[i] if panel_labels is not None else chr(97 + i)
        ax.set_title(f"({panel_label}) {title}", loc="left", fontsize=8, pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.axison:
            ax.grid(alpha=0.14, lw=0.5)
            ax.set_axisbelow(True)
        ax.yaxis.get_offset_text().set_x(0.18)
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_formatter(NullFormatter())


def light_strokes(fig, *, preserve_event=False):
    """Use lighter publication strokes without changing fonts, layouts or values."""
    preserved = fig.axes[0] if preserve_event else None

    def shrink(line):
        line.set_linewidth(line.get_linewidth() * 0.6)
        if line.get_marker() not in (None, "None", "none", "", " "):
            face = to_rgba(line.get_markerfacecolor())
            hollow = face[3] == 0 or all(v > 0.98 for v in face[:3])
            line.set_markersize(line.get_markersize() * (0.65 if hollow else 0.55))
            line.set_markeredgewidth(line.get_markeredgewidth() * 0.6)

    for ax in fig.findobj(match=Axes):
        if ax is preserved:
            continue
        for line in ax.lines:
            shrink(line)
        for collection in ax.collections:
            if isinstance(collection, LineCollection):
                collection.set_linewidth((np.asarray(collection.get_linewidth()) * 0.6).tolist())
            elif isinstance(collection, PathCollection):
                collection.set_sizes(collection.get_sizes() * 0.55**2)
                collection.set_linewidth((np.asarray(collection.get_linewidth()) * 0.6).tolist())
        for spine in ax.spines.values():
            spine.set_linewidth(spine.get_linewidth() * 0.75)
        for line in (*ax.get_xgridlines(), *ax.get_ygridlines()):
            line.set_linewidth(line.get_linewidth() * 0.6)
        for tick in (
            *ax.xaxis.get_major_ticks(),
            *ax.xaxis.get_minor_ticks(),
            *ax.yaxis.get_major_ticks(),
            *ax.yaxis.get_minor_ticks(),
        ):
            for line in (tick.tick1line, tick.tick2line):
                line.set_markeredgewidth(line.get_markeredgewidth() * 0.75)
        legend = ax.get_legend()
        if legend:
            for line in legend.get_lines():
                shrink(line)
    for legend in fig.legends:
        for line in legend.get_lines():
            shrink(line)


def finish(fig, directory, name, caption, captions):
    light_strokes(fig, preserve_event=name == "intuition")
    save(fig, directory / name)
    (directory / (name + ".txt")).write_text(caption + "\n", encoding="utf-8")
    captions[str(directory / name)] = caption


def time_axis(ax, maximum=480):
    ax.set_xscale("symlog", linthresh=1)
    ticks = [v for v in (0, 1, 10, maximum) if v <= maximum]
    ticks = list(dict.fromkeys(ticks))
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set(xlim=(0, maximum), xlabel=r"Scaled time $\tau$")


def exposure_event(ax):
    """Schematic finite list; coordinates are not observed opinions or rates."""
    ax.set(xlim=(-0.02, 1.43), ylim=(0, 1), title="One exposure event")
    positions = {"i": (0.12, 0.56), "f": (0.69, 0.84), "k": (0.69, 0.54), "j": (0.69, 0.25)}
    for target, color, style in (("f", COLORS[2], "-"), ("k", COLORS[2], ":"), ("j", COLORS[4], "--")):
        ax.annotate(
            "",
            xy=positions[target],
            xytext=positions["i"],
            arrowprops={"arrowstyle": "->", "color": color, "linestyle": style, "lw": 0.9, "shrinkA": 7, "shrinkB": 7},
        )
    for node, point in positions.items():
        ax.plot(*point, "o", color=COLORS[2] if node != "j" else COLORS[4], ms=5)
    ax.text(-0.01, 0.37, r"Receiver $x$", fontsize=6.5)
    ax.text(0.76, 0.84, "Accepted followee\n" + r"$x+\delta$, $0<|\delta|\leq\epsilon$", va="center", fontsize=6.5)
    ax.text(0.76, 0.54, "Recommendation\n" + r"at $x$", va="center", fontsize=6.5)
    ax.text(0.76, 0.25, r"Followee $y$" + "\n" + r"$|y-x|>\epsilon$", va="center", fontsize=6.5)
    ax.text(0.0, 0.03, "Zero added displacement;\nan eligible replacement", fontsize=7)
    ax.set_axis_off()


def edge_gap_distribution(rows):
    """Push normalized edge-cell masses onto source-minus-target bin centres.

    The input mass is e=E/kbar, already normalized to one. This projection
    retains opinion gaps but does not reconstruct the full joint edge measure.
    """
    curves, checks = {}, {}
    for source in ("micro", "pair"):
        selected = [row for row in rows if row["source"] == source]
        if not selected:
            raise ValueError(f"missing edge-gap source: {source}")
        bins = int(selected[0]["bins"])
        if len(selected) != bins * bins or any(int(row["bins"]) != bins for row in selected):
            raise ValueError("edge-gap projection requires one complete shared-grid snapshot per source")
        width = 2.0 / bins
        centres = np.arange(1 - bins, bins) * width
        borders = np.r_[centres - width / 2, centres[-1] + width / 2]
        mass = np.zeros(2 * bins - 1)
        maximum_coordinate_error = 0.0
        energy_joint = 0.0
        epsilon = selected[0]["epsilon"]
        for row in selected:
            index = int(row["i"]) - int(row["j"]) + bins - 1
            difference = row["x"] - row["y"]
            maximum_coordinate_error = max(maximum_coordinate_error, abs(difference - centres[index]))
            if not np.isfinite(row["mass"]) or row["mass"] < -1e-14:
                raise ValueError("edge-cell masses must be finite and nonnegative")
            mass[index] += row["mass"]
            energy_joint += row["mass"] * min(difference * difference, epsilon * epsilon) / 2
        if not np.isclose(mass.sum(), 1.0, rtol=0, atol=1e-10) or maximum_coordinate_error > 1e-12:
            raise ValueError("edge-gap projection changed normalization or source-minus-target coordinates")
        energy_gap = float(mass @ (np.minimum(centres * centres, epsilon * epsilon) / 2))
        if abs(energy_joint - energy_gap) > 1e-12:
            raise ValueError("edge-gap projection changed the binned truncated edge energy")
        density = mass / width
        curves[source] = (centres, borders, mass, density)
        checks[source] = {
            "mass": float(mass.sum()),
            "density_integral": float(density.sum() * width),
            "gap_bin_width": width,
            "gap_bins": len(mass),
            "endpoint_bins": bins,
            "source_minus_target_maximum_error": maximum_coordinate_error,
            "binned_truncated_energy_projection_error": abs(energy_joint - energy_gap),
            "concordant_mass": float(mass[np.abs(centres) <= epsilon].sum()),
            "same_bin_mass": float(mass[bins - 1]),
        }
    return curves, checks


def draw_edge_gap(ax, curves, epsilon):
    """Full opinion-gap support with a linear, same-density-scale central zoom."""
    inset = ax.inset_axes([0.59, 0.42, 0.40, 0.54])
    for source, color, style in (("micro", ".25", "-"), ("pair", COLORS[2], "--")):
        _, borders, _, density = curves[source]
        for target in (ax, inset):
            target.stairs(density, borders, color=color, ls=style, lw=0.85)
    for boundary in (-epsilon, epsilon):
        ax.axvline(boundary, color=COLORS[4], ls=":", lw=0.65, zorder=0)
    maximum = max(float(curve[3].max()) for curve in curves.values()) * 1.10
    ax.set(
        title="Edge-gap snapshot",
        xlabel=r"Gap $s=x-y$",
        ylabel=r"Binned $\gamma(s)$",
        xlim=(-2, 2),
        ylim=(0, maximum),
        xticks=(-2, 0, 2),
    )
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.text(-epsilon - 0.04, maximum * 0.13, r"$-\epsilon$", color=COLORS[4], ha="right", fontsize=6)
    ax.text(epsilon + 0.04, maximum * 0.13, r"$\epsilon$", color=COLORS[4], ha="left", fontsize=6)
    inset.set(xlim=(-0.075, 0.075), ylim=(0, maximum), xticks=(-0.05, 0, 0.05), yticks=())
    inset.set_xticklabels(("−.05", "0", ".05"))
    inset.tick_params(labelsize=5, length=1.5, pad=1)
    inset.set_title("Zoom near zero", fontsize=5.5, pad=2)
    inset.set_facecolor("white")
    inset.grid(False)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color(".55")
        spine.set_linewidth(0.45)
    return inset


def intuition(data, epsilon, output, captions):
    nodes = data.rows("representative_nodes.csv", epsilon)
    edges = data.rows("representative_edges.csv.gz", epsilon)
    response = data.rows("representative_response.csv", epsilon)
    if not nodes or not edges or not response:
        raise ValueError("intuition needs representative fields and response; run analyze first")
    info = nodes[0]
    processes = int(info["processes"])
    microscopic = "one microscopic process" if processes == 1 else f"{processes} microscopic processes"
    horizon = max(r["tau"] for r in response)
    fig, axes = plt.subplots(
        1, 4, figsize=(7.1, 2.35), gridspec_kw={"width_ratios": (1.4, 1.0, 1.15, 1.15)}, layout="constrained"
    )
    exposure_event(axes[0])
    for source, color, ls in (("micro", ".25", "-"), ("pair", COLORS[2], "--")):
        rs = sorted([r for r in nodes if r["source"] == source], key=lambda r: r["bin"])
        width = 2 / int(rs[0]["bins"])
        borders = np.r_[[r["x"] - width / 2 for r in rs], rs[-1]["x"] + width / 2]
        axes[1].stairs([r["density"] for r in rs], borders, color=color, ls=ls)
    axes[1].set(
        xlabel=r"Opinion $x$", ylabel=r"Binned $\rho(x)$", title="Node snapshot", xlim=(-1, 1), xticks=(-1, 0, 1)
    )
    axes[1].yaxis.set_major_locator(MaxNLocator(4))
    gap_curves, _ = edge_gap_distribution(edges)
    draw_edge_gap(axes[2], gap_curves, epsilon)
    for channel, color in (("node", COLORS[2]), ("edge", COLORS[4])):
        for source, ls in (("micro", "-"), ("pair", "--")):
            rs = sorted(
                [r for r in response if r["source"] == source and r["channel"] == channel], key=lambda r: r["tau"]
            )
            axes[3].plot([r["tau"] for r in rs], [r["remaining"] for r in rs], color=color, ls=ls, lw=1.05)
    time_axis(axes[3], horizon)
    axes[3].set(ylim=(-0.05, 1.05), ylabel=r"$S_X(\tau/\alpha;c_X^{\rm ref})$", title="Energy response")
    decorate(axes)
    axes[0].grid(False)
    handles = [
        Line2D([], [], color=".2", label="Microscopic", lw=1.2),
        Line2D([], [], color=".2", ls="--", label="Measure map", lw=1.2),
        Line2D([], [], color=COLORS[2], label=r"Node ($\rho$)", lw=1.2),
        Line2D([], [], color=COLORS[4], label=r"Edge ($E$)", lw=1.2),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    caption = (
        "Figure 1. (a) Schematic finite-exposure event: a recommendation at the receiver's opinion adds no "
        "displacement but enters the concordant count and can replace a discordant followee. Schematic coordinates "
        "are not measured opinions or rates. "
        f"(b,c) HK Opinion4, epsilon={epsilon:g}, N={info['population']:g}, initial 0, tau={info['tau']:g}; "
        f"binned node and normalized edge-gap distributions use {microscopic} and its matched measure map. "
        "The edge gap is source minus target, s=x-y, projected from e=E/kbar on existing endpoint-bin centres; "
        "the full range is [-2,2] with guides at +/-epsilon and an inset spanning [-.075,.075]. "
        "This one-dimensional projection does not retain the full joint edge measure. "
        "(d) Four remaining-energy curves from the same processes and prediction, "
        f"using each raw curve's own final-10% median on tau<={horizon:g}; signed residuals are retained. "
        "Solid: microscopic; dashed: measure map. Blue/orange energy curves: node/edge. "
        "Parameters: alpha=.02, q=.04, degree=15, recommended list=10, recommendation tolerance=.4, "
        "steepness=4, dt=1, D0=0, B=161, 33-point HK quadrature."
    )
    finish(fig, output, "intuition", caption, captions)


def matched(data, epsilon, output, captions, *, variant="v1"):
    """Both initial states, with separate (v1) or overlaid (v2) energy panels."""
    if variant not in ("v1", "v2"):
        raise ValueError(f"unknown matched figure variant: {variant}")
    protocol = data.plan["analysis_protocol"]
    rows = data.rows("matched_curves.csv", epsilon)
    areas = [
        r
        for r in data.rows("conditional_means.csv", epsilon)
        if matches(
            r,
            population=protocol["matched_population"],
            bins=protocol["matched_bins"],
            quadrature=protocol["matched_quadrature"],
            horizon=protocol["maximum_horizon_tau"],
            plateau_reference="own_endpoint",
        )
    ]
    separate = variant == "v1"
    fig = plt.figure(figsize=(7.1, 5.4 if separate else 3.65), layout="constrained")
    gs = fig.add_gridspec(3 if separate else 2, 4, height_ratios=[1, 1, 1.05] if separate else [1, 1.05])
    panels = (
        [(initial, rule, (channel,)) for channel in ("node", "edge") for rule in RULES for initial in (0, 1)]
        if separate
        else [(initial, rule, ("node", "edge")) for rule in RULES for initial in (0, 1)]
    )
    top: list[Axes] = []
    for j in range(len(panels)):
        row, col = divmod(j, 4)
        top.append(
            fig.add_subplot(
                gs[row, col], sharey=top[j - 1] if col % 2 else None, sharex=top[col] if separate and row else None
            )
        )
    bottom = [fig.add_subplot(gs[-1, :2]), fig.add_subplot(gs[-1, 2:])]
    curve_styles = {"node": ("-", "--"), "edge": (":", "-.")}
    for ax, (initial, rule, channels) in zip(top, panels):
        for channel in channels:
            microscopic_style, map_style = ("-", "--") if separate else curve_styles[channel]
            matched_energy(ax, rows, rule, initial, channel, microscopic_style, map_style)
        time_axis(ax)
        rule_label = "HK" if rule == "hk" else "Deffuant"
        label = (r"\rho" if channels[0] == "node" else "E") if separate else "X"
        ax.set(
            ylabel=rf"$\mathcal{{U}}_{label}/\mathcal{{E}}_\star$",
            title=f"{rule_label} / {channels[0]}\nInitial {initial}"
            if separate
            else f"{rule_label} / initial {initial}",
        )
        ax.yaxis.set_major_locator(MaxNLocator(3))
    for j, ax in enumerate(top):
        row, col = divmod(j, 4)
        if col % 2:
            ax.set_ylabel("")
            ax.tick_params(axis="y", which="both", labelleft=False)
            ax.yaxis.get_offset_text().set_visible(False)
        if separate and row == 0:
            ax.set_xlabel("")
            ax.tick_params(axis="x", which="both", labelbottom=False)
    for ax, channel in zip(bottom, ("node", "edge")):
        for j, idx in enumerate((0, 2, 4)):
            for rule, offset in zip(RULES, (-0.16, 0.16)):
                for initial, marker in ((0, "o"), (1, "s")):
                    rs = [
                        r
                        for r in areas
                        if matches(
                            r, dynamics=rule, initial=initial, recommender=KERNELS[idx][0], steepness=KERNELS[idx][1]
                        )
                    ]
                    for r in rs:
                        x = j + offset + (initial - 0.5) * 0.1
                        ax.vlines(x, r[channel + "_lower"], r[channel + "_upper"], color=COLORS[idx], lw=1)
                        ax.plot(
                            x,
                            r[channel + "_mean"],
                            marker,
                            mec=COLORS[idx],
                            mfc=COLORS[idx] if rule == "hk" else "white",
                            ms=3.5,
                        )
                        ax.plot(x + 0.035, r["pair_" + channel + "_mean"], "x", color=COLORS[idx], ms=4)
        symbol = r"\rho" if channel == "node" else "E"
        ax.set(
            xticks=range(3),
            xticklabels=[LABELS[i] for i in (0, 2, 4)],
            ylabel=rf"$\widehat\Theta_{symbol}$",
            title=f"{channel.capitalize()} residual area",
            xlim=(-0.45, 2.45),
            yscale="log",
        )
    panel_labels = [f"{chr(97 + j % 4)}{j // 4 + 1}" for j in range(8)] + ["e", "f"] if separate else None
    decorate([*top, *bottom], panel_labels=panel_labels)
    handles = [Line2D([], [], color=COLORS[i], label=LABELS[i]) for i in (0, 2, 4)]
    styles = (
        (("-", "Microscopic"), ("--", "Measure map"))
        if separate
        else (("-", "Node / microscopic"), ("--", "Node / map"), (":", "Edge / microscopic"), ("-.", "Edge / map"))
    )
    handles += [Line2D([], [], color=".3", ls=ls, label=label) for ls, label in styles]
    handles += [
        Line2D([], [], color=".3", ls="", marker=m, label=label)
        for m, label in (("o", "Initial 0"), ("s", "Initial 1"), ("x", "Map area"))
    ]
    handles += [
        Line2D([], [], color=".3", ls="", marker="o", mfc=fill, label=label)
        for fill, label in ((".3", "HK (filled)"), ("white", "Deffuant (hollow)"))
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5 if separate else 4, frameon=False)
    layout_description = (
        "First row (a1-d1): raw node energies; second row (a2-d2): raw edge energies. "
        "Columns are HK/0, HK/1, Deffuant/0, Deffuant/1. Corresponding columns share time axes; "
        "only the second row displays time labels. "
        if separate
        else "Top row: HK/0, HK/1, Deffuant/0, Deffuant/1, overlaying raw node and edge energies. "
        "Solid/dashed lines show microscopic/map node energies; dotted/dash-dot lines show microscopic/map edge energies. "
    )
    caption = (
        f"Matched microscopic and measure-map dynamics ({variant}), epsilon={epsilon:g}, N=500, r=2. "
        + layout_description
        + "Adjacent initial-state panels share energy scales within each rule; only left panels display y labels. "
        + "Each microscopic mean uses eight conditional processes and 95% whole-process bootstrap bands. "
        "Time is linear up to tau=1 and logarithmic thereafter. Bottom (e,f): node and edge areas for both initial graphs; circles/squares "
        "denote initial 0/1, filled/hollow HK/Deffuant, crosses predictions. The bootstrap conditions on each "
        "initial state; processes are not independent initial states. Own-reference areas use each mean curve's "
        f"final-10% median through tau={protocol['maximum_horizon_tau']:g}, recomputed in 1000 resamples. "
        "B=161 and 33-point HK quadrature. These are finite-window areas."
    )
    finish(fig, output, "matched" if separate else "matched_overlaid", caption, captions)


def matched_energy(ax, rows, rule, initial, channel, microscopic_style, map_style):
    """Draw the same saved mean, uncertainty band and prediction in either layout."""
    for idx in (0, 2, 4):
        rs = sorted(
            [
                r
                for r in rows
                if matches(
                    r,
                    dynamics=rule,
                    channel=channel,
                    initial=initial,
                    recommender=KERNELS[idx][0],
                    steepness=KERNELS[idx][1],
                )
            ],
            key=lambda r: r["tau"],
        )
        t = [r["tau"] for r in rs]
        ax.fill_between(
            t, [r["lower"] for r in rs], [r["upper"] for r in rs], color=COLORS[idx], alpha=0.16, lw=0, rasterized=True
        )
        ax.plot(t, [r["mean"] for r in rs], color=COLORS[idx], lw=1.2, ls=microscopic_style)
        ax.plot(t, [r["pair"] for r in rs], color=COLORS[idx], lw=1.05, ls=map_style)


def scaling(data, output, captions):
    epsilons = data.plan["analysis_protocol"].get("confidence_radii", [0.4])
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.75), layout="constrained")
    alphas = sorted({t["parameters"]["alpha"] for t in data.plan["tasks"] if "scaling" in t["roles"]})
    eps_colors = ["#0072b2", "#d55e00", "#009e73"]
    for row, rule in enumerate(RULES):
        for col, channel in ((0, "node"), (2, "edge")):
            ax = axes[row, col]
            for epsilon, color in zip(epsilons, eps_colors):
                tasks = [
                    t
                    for t in data.plan["tasks"]
                    if t["kind"] == "measure"
                    and "scaling" in t["roles"]
                    and matches(
                        t["parameters"],
                        dynamics=rule,
                        epsilon=epsilon,
                        recommender="opinion_random",
                        steepness=4.0,
                        ratio=2.0,
                    )
                ]
                cases = sorted([data.bundle.case(t, fields=False) for t in tasks], key=lambda c: c["alpha"])
                if not cases:
                    continue
                reference, largest = cases[0], cases[-1]
                name = channel + "_energy"
                # The envelope is a display range, not a statistical uncertainty band.
                # Interpolate only inside every curve's recorded interval.
                stop = min(c["tau"][-1] for c in cases)
                common = reference["tau"][reference["tau"] <= stop]
                values = np.array([np.interp(common, c["tau"], c[name]) for c in cases])
                ax.fill_between(common, values.min(0), values.max(0), color=color, alpha=0.22, lw=0)
                ax.plot(reference["tau"], reference[name], color=color, lw=1.3)
                targets = np.geomspace(max(largest["tau"][1], 0.1), largest["tau"][-1], 9)
                indices = np.unique([np.argmin(np.abs(largest["tau"] - at)) for at in targets])
                ax.plot(
                    largest["tau"][indices],
                    largest[name][indices],
                    ls="",
                    marker="o",
                    mfc="white",
                    mec=color,
                    ms=2.8,
                    mew=0.8,
                )
            time_axis(ax)
            symbol = r"\rho" if channel == "node" else "E"
            ax.set(ylabel=rf"$\mathcal{{U}}_{symbol}/\mathcal{{E}}_\star$")
            ax.set_title(("HK" if rule == "hk" else "Deffuant") + f" / {channel}")
            error = axes[row, col + 1]
            for epsilon, color in zip(epsilons, eps_colors):
                rs = [
                    r
                    for r in data.rows("scaling.csv", epsilon)
                    if matches(r, dynamics=rule, energy=channel + "_energy")
                ]
                updates = sorted({r["alpha"] for r in rs})
                error.plot(
                    updates,
                    [100 * max(r["relative_max"] for r in rs if r["alpha"] == a) for a in updates],
                    "o-",
                    ms=2.5,
                    color=color,
                    lw=1.1,
                )
            error.set(
                xscale="log",
                yscale="log",
                xlabel=r"Opinion-update rate $\alpha$",
                ylabel=f"{channel.capitalize()} gap (%)",
                title="Maximum error",
            )
            updates = sorted(set(alphas) - {min(alphas)})
            error.set_xticks([updates[0], updates[-1]], [f"{updates[0]:g}", f"{updates[-1]:g}"])
    decorate(axes)
    handles: list[Line2D | Patch] = [
        Line2D([], [], color=c, label=rf"$\epsilon={e:g}$") for e, c in zip(epsilons, eps_colors)
    ]
    handles += [
        Line2D([], [], color=".3", lw=1.3, label=rf"$\alpha={min(alphas):g}$"),
        Line2D([], [], color=".3", ls="", marker="o", mfc="white", ms=3, label=rf"$\alpha={max(alphas):g}$"),
        Patch(facecolor=".5", alpha=0.22, label="Range of all updates"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    caption = (
        "Figure 3. Rows: HK, Deffuant; columns: raw node energy, node error, raw edge energy, edge error. "
        "Colors identify epsilon=.2,.4,.8. Solid curves use alpha=.0025, hollow markers alpha=.04; "
        "shading spans all five rates on the common observed interval, with linear display interpolation "
        "and no extrapolation. It is a calculated range, not a confidence band. "
        "Representative paths use Opinion4, r=2, with q=r*alpha, uniform initial node measure and random mixing. "
        "Error panels use the opinion-update rate alpha at dt=1. "
        "Errors maximize the raw-energy gap over all five recommendation laws and r=.25,2,10, separately "
        "for each epsilon, rule and energy. Each comparison uses alpha_ref=.0025, its common observed interval, "
        "and the larger of the reference initial magnitude and range as denominator. No alignment or tail "
        "extension. B=161, 33-point HK quadrature; spatial error is assessed separately."
    )
    finish(fig, output, "scaling", caption, captions)


def rate_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.05, 45)
    ax.set_xticks([0.0625, 0.25, 1, 4, 16, 32], ["0", ".25", "1", "4", "16", "32"])
    ax.axvline(0.0884, color=".7", ls=":", lw=0.7)
    ax.set_xlabel(r"Relative rate $r=q/\alpha$")


def response_curve(ax, rs, value, flag, color, ls="-"):
    rs = sorted(rs, key=lambda r: r["ratio"])
    xs = np.array([r["ratio"] if r["ratio"] else 0.0625 for r in rs])
    ys = np.array([r[value] for r in rs])
    good = np.array([r[flag] == "True" for r in rs])
    positive = np.array([r["ratio"] > 0 for r in rs])
    ax.plot(xs[positive], np.where(good[positive], ys[positive], np.nan), color=color, ls=ls, lw=1.15)
    for valid, fill in ((True, color), (False, "white")):
        pick = (good == valid) & np.isfinite(ys)
        ax.plot(xs[pick], ys[pick], "o", mfc=fill, mec=color, ms=3)


def recommendation(data, output, captions, *, relative=False):
    epsilons = data.plan["analysis_protocol"].get("confidence_radii", [0.4])
    fig, axes = plt.subplots(2, len(epsilons), figsize=(7.1, 3.7), layout="constrained", squeeze=False)
    styles = ["-", ":", "--", "-.", (0, (5, 1, 1, 1))]
    for col, epsilon in enumerate(epsilons):
        rows = data.rows("recommendation.csv", epsilon)
        for row, rule in enumerate(RULES):
            ax = axes[row, col]
            for i, (rec, z) in enumerate(KERNELS):
                rs = [r for r in rows if matches(r, dynamics=rule, recommender=rec, steepness=z)]
                response_curve(
                    ax,
                    rs,
                    "shift" if relative else "delta",
                    "shift_confirmed" if relative else "confirmed",
                    COLORS[i],
                    styles[i],
                )
            rate_axis(ax)
            if relative:
                baseline = sorted(
                    [r for r in rows if matches(r, dynamics=rule, recommender="random", steepness=1.0)],
                    key=lambda r: r["ratio"],
                )
                response_curve(
                    ax,
                    [{**r, "equal_area": -r["delta"]} for r in baseline],
                    "equal_area",
                    "confirmed",
                    ".25",
                    (0, (1, 2)),
                )
                ax.axhline(0, color=COLORS[0], lw=0.7)
            else:
                ax.axhline(0, color=".4", lw=0.7)
            ax.set(
                ylabel=r"$\Delta_a-\Delta_{\rm Random}$"
                if relative
                else r"$\log(\widehat\Theta_E/\widehat\Theta_\rho)$",
                title=("HK" if rule == "hk" else "Deffuant") + rf", $\epsilon={epsilon:g}$",
            )
    decorate(axes)
    handles = [Line2D([], [], color=c, ls=ls, label=label) for c, ls, label in zip(COLORS, styles, LABELS)]
    if relative:
        handles.append(Line2D([], [], color=".25", ls=(0, (1, 2)), label=r"Equal areas ($\Delta_a=0$)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3 if relative else 5, frameon=False)
    caption = (
        "Figure 4. Rows: HK, Deffuant; columns: epsilon=.2,.4,.8. All panels show the log ratio of observed "
        "edge and node residual-energy areas under the five recommendation laws. Own-final-10%-median "
        "references and each trajectory's actual horizon (tau=159.8-480 in the formal design) are retained. "
        "Hollow markers flag either unconfirmed plateau and connecting segments break there; q=0 is isolated "
        "at the left. Alpha=.02, degree=15, recommendations=10, tolerance=.4, dt=1, D0=0, B=161, 33-point HK "
        "quadrature, uniform initial node measure and random mixing. Sign changes concern finite-window energy "
        "areas; they do not determine infinite-time relaxation or polarization/segregation formation order."
    )
    if relative:
        caption = caption.replace(
            "All panels show the log ratio of observed edge and node residual-energy areas under the five recommendation laws.",
            "All panels show each recommendation's log-area-ratio difference from Random at the same rate and configuration.",
        )
        caption += (
            " Main-text coordinates: subtract the Random log ratio at each identical rate and "
            "configuration. Random is therefore flat at zero; the original equal-area line moves "
            "to minus the Random log ratio. Confirmation flags also require the Random reference."
        )
    finish(
        fig,
        output,
        "recommendation_relative" if relative else "recommendation_absolute",
        caption,
        captions,
    )


def population_series(rows, metric, tau):
    for idx in (0, 2):
        recommender, steepness = KERNELS[idx]
        for rule, ls in zip(RULES, ("-", "--")):
            series = sorted(
                (
                    row
                    for row in rows
                    if matches(row, metric=metric, recommender=recommender, steepness=steepness, dynamics=rule, tau=tau)
                ),
                key=lambda row: row["population"],
            )
            yield [row["population"] for row in series], series, COLORS[idx], ls


def population(data, epsilon, output, captions):
    at = data.plan["analysis_protocol"]["population_horizon_tau"]
    structure = data.rows("population_structure.csv", epsilon)
    variation = data.rows("population_variation.csv", epsilon)
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.9), sharex=True, layout="constrained")
    for ax, metric, title, ylabel, boundary in zip(
        axes[:, 0],
        ("opinion_variance", "excess_concordance"),
        ("Node structure", "Edge structure"),
        ("Mean opinion variance", "Mean excess concordance"),
        (1e-4, 0),
    ):
        for ns, rows, color, ls in population_series(structure, metric, at):
            means = [row["mean"] for row in rows]
            predictions = [row["mean"] - row["signed_bias"] for row in rows]
            ax.fill_between(ns, [row["lower"] for row in rows], [row["upper"] for row in rows], color=color, alpha=0.10)
            ax.plot(ns, predictions, "s" + ls, color=color, mfc="white", ms=6.5, lw=0.85)
            ax.plot(ns, means, "o" + ls, color=color, ms=5, zorder=3)
        ax.axhline(boundary, color=".35", ls=":", lw=1.2)
        ax.set(title=title, ylabel=ylabel)

    residual = "conditional_bias_squared_corrected"
    axes[1, 2].sharey(axes[0, 2])
    axes[0, 2].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    for error_ax, ratio_ax, metric, title in zip(
        axes[:, 1], axes[:, 2], ("node_cdf", "edge_cdf"), ("Node CDF", "Joint edge CDF")
    ):
        for ns, rows, color, ls in population_series(variation, metric, at):
            errors = [row[residual] for row in rows]
            ratios = [
                row[residual] / row["process_variance"] if row["process_variance"] > 0 else np.nan for row in rows
            ]
            error_ax.plot(ns, errors, "o" + ls, color=color, ms=5)
            error_ax.fill_between(
                ns,
                [row[residual + "_loio_min"] for row in rows],
                [row[residual + "_loio_max"] for row in rows],
                color=color,
                alpha=0.10,
            )
            ratio_ax.plot(ns, ratios, "o" + ls, color=color, ms=5)
        error_ax.axhline(0, color=".65", lw=0.65)
        error_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        error_ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        error_ax.set(title=title, ylabel=r"$\widehat{\mathrm{Err}}_{\rm mean}$")
        ratio_ax.set(title="Relative residual", ylabel=r"$\widehat{\mathrm{Err}}_{\rm mean}/W$")

    ns = sorted({row["population"] for row in structure})
    for ax in axes[:, 2]:
        reference_line = ax.axhline(
            1, color=".35", ls=(0, (4, 3)), lw=1.2, zorder=1, label=r"Error equals process variance $W$"
        )
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [f"{n:g}" for n in ns])
    for ax in axes[1]:
        ax.set_xlabel(r"Population $N$")
    axes[0, 2].set_ylim(bottom=min(0, axes[0, 2].get_ylim()[0]))
    decorate(axes)
    conditions = condition_legend()
    fig.legend(
        handles=[
            conditions[0],
            Line2D([], [], color=".25", marker="o", ls="none", ms=5, label="Microscopic mean"),
            conditions[1],
            Line2D([], [], color=".25", marker="s", mfc="white", ls="none", ms=6.5, label="Matched measure map mean"),
            conditions[2],
            reference_line,
            conditions[3],
        ],
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    caption = (
        f"Figure 5. Matched comparisons across population sizes at epsilon={epsilon:g}, r=2 and tau={at:g}. "
        "Rows show node and edge responses; columns show collective structure, corrected CDF residuals, "
        "and residuals divided by process variance W. Panels a,d show microscopic and matched map ensemble "
        "means from the same initial states. Dotted lines mark the near-consensus boundary at variance "
        "1e-4 in a and the independent-pairing reference at zero excess concordance in d. Shading gives "
        "exploratory 95% whole-initial-group bootstrap intervals for the microscopic means. Panels b,e show "
        "the corrected squared conditional-mean residual for node and joint-edge CDFs, with "
        "leave-one-initial-out sensitivity ranges. Panels c,f divide "
        "each residual by the corresponding within-initial-state process variance W. The dashed line at 1 marks "
        "equality with W. Ratios require positive W. All process outcomes contribute to the estimates."
    )
    finish(fig, output, "population", caption, captions)


def supplementary_population(data, epsilon, output, captions):
    structure = data.rows("population_structure.csv", epsilon)
    variation = data.rows("population_variation.csv", epsilon)
    at = data.plan["analysis_protocol"]["population_horizon_tau"]
    panels = [
        (structure, "opinion_variance", "mean", "lower", "upper", "Continuous opinion\nvariance"),
        (structure, "excess_concordance", "mean", "lower", "upper", "Excess concordance"),
        (
            variation,
            "node_cdf",
            "process_variance",
            "process_variance_loio_min",
            "process_variance_loio_max",
            "Node CDF\nprocess variance W",
        ),
        (
            variation,
            "node_cdf",
            "initial_variance_corrected",
            "initial_variance_corrected_loio_min",
            "initial_variance_corrected_loio_max",
            "Node CDF\ncorrected initial variation I",
        ),
        (
            variation,
            "edge_cdf",
            "process_variance",
            "process_variance_loio_min",
            "process_variance_loio_max",
            "Joint edge CDF\nprocess variance W",
        ),
        (
            variation,
            "edge_cdf",
            "initial_variance_corrected",
            "initial_variance_corrected_loio_min",
            "initial_variance_corrected_loio_max",
            "Joint edge CDF\ncorrected initial variation I",
        ),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 5.35), layout="constrained")
    for ax, (source, metric, point, low, high, label) in zip(axes.flat, panels):
        for ns, rs, color, ls in population_series(source, metric, at):
            ax.plot(ns, [r[point] for r in rs], "o" + ls, color=color, ms=4)
            ax.fill_between(ns, [r[low] for r in rs], [r[high] for r in rs], color=color, alpha=0.10)
        ns = sorted({r["population"] for r in source})
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [f"{n:g}" for n in ns])
        ax.set(xlabel="Population N", ylabel=label)
        ax.axhline(0, color=".65", lw=0.65)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    axes[0, 0].set_title("Initial-group bootstrap")
    axes[0, 1].set_title("Initial-group bootstrap")
    for ax in axes[1:].flat:
        ax.set_title("LOIO sensitivity range")
    decorate(axes)
    fig.legend(handles=condition_legend(), loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    caption = (
        f"Figure 5. Population design at fixed r=2 and tau={at:g}, Random/Opinion4 and both update rules. "
        "Panels a,b show means of microscopic observables, with exploratory bootstrap intervals resampling entire "
        "initial-state groups. Panels c–f use weighted node/joint-edge CDF norms; shading is the leave-one-initial-out "
        "minimum–maximum range, not a 95% confidence interval. All branches, including near-consensus outcomes, "
        "are retained. Corrected I may be negative. Near-consensus locations can still differ in CDF coordinates; "
        "floating-point-level corrections are not evidence of physical amplification. "
        "The tested sizes do not establish an asymptotic population law."
    )
    finish(fig, output, "population", caption, captions)


def absolute_areas(data, output, captions):
    """All confidence radii in columns, HK node/edge then Deffuant node/edge in rows."""
    epsilons = data.plan["analysis_protocol"].get("confidence_radii", [0.4])
    fig, axes = plt.subplots(4, len(epsilons), figsize=(7.1, 6.6), squeeze=False, layout="constrained")
    for col, epsilon in enumerate(epsilons):
        rows = data.rows("mean_release.csv", epsilon)
        rows = [r for r in rows if "effects" in r["roles"].split(",") and r["is_observed_endpoint"] == "True"]
        for row, (rule, channel) in enumerate((r, c) for r in RULES for c in ("node", "edge")):
            ax = axes[row, col]
            for idx, (rec, z) in enumerate(KERNELS):
                rs = [r for r in rows if matches(r, dynamics=rule, channel=channel, recommender=rec, steepness=z)]
                response_curve(ax, rs, "mean_tau", "plateau_confirmed", COLORS[idx])
            rate_axis(ax)
            symbol = r"\rho" if channel == "node" else "E"
            rule_label = "HK" if rule == "hk" else "Deffuant"
            ax.set(
                ylabel=rf"$\widehat\Theta_{symbol}$",
                yscale="log",
                title=rf"{rule_label} / {channel}; $\epsilon={epsilon:g}$",
            )
            if row < 3:
                ax.set_xlabel("")
    decorate(axes)
    fig.legend(handles=kernel_legend(), loc="outside lower center", ncol=5, frameon=False)
    finish(
        fig,
        output,
        "absolute_areas",
        "Supplement: restricted node and edge residual-energy areas. Columns are epsilon="
        + ", ".join(f"{e:g}" for e in epsilons)
        + "; rows are HK node, HK edge, Deffuant node, Deffuant edge. Each curve uses its own final-10% "
        "median reference and observed horizon. Hollow markers denote unconfirmed plateaus and break connecting "
        "segments. The q=0 boundary is isolated; nonmonotone contributions are retained without clipping.",
        captions,
    )


def supplementary(data, epsilon, output, captions, selected):
    if "numerics" in selected:
        numerical_controls(data, epsilon, output, captions)
    if "population" not in selected:
        return
    rows = data.rows("population_variation.csv", epsilon)
    for n in sorted({r["population"] for r in rows}):
        fig, axes = plt.subplots(3, 2, figsize=(7.1, 5.5), layout="constrained")
        for col, metric in enumerate(("node_cdf", "edge_cdf")):
            for ax, component, label in zip(
                axes[:, col],
                ("process_variance", "initial_variance_corrected", "conditional_bias_squared_corrected"),
                ("W", "I", "B²"),
            ):
                for idx in (0, 2):
                    for rule, ls in zip(RULES, ("-", "--")):
                        rs = sorted(
                            [
                                r
                                for r in rows
                                if matches(
                                    r,
                                    metric=metric,
                                    population=n,
                                    dynamics=rule,
                                    recommender=KERNELS[idx][0],
                                    steepness=KERNELS[idx][1],
                                )
                            ],
                            key=lambda r: r["tau"],
                        )
                        t = [r["tau"] for r in rs]
                        ax.plot(t, [r[component] for r in rs], "o" + ls, color=COLORS[idx], ms=3)
                        ax.fill_between(
                            t,
                            [r[component + "_loio_min"] for r in rs],
                            [r[component + "_loio_max"] for r in rs],
                            color=COLORS[idx],
                            alpha=0.1,
                        )
                ax.set(xlabel=r"$\tau$", ylabel=metric.replace("_", " ") + " " + label)
                ax.axhline(0, color=".6", lw=0.65)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        decorate(axes)
        fig.legend(handles=condition_legend(), loc="outside lower center", ncol=4, frameon=False, fontsize=7)
        fig.suptitle(rf"Population N={n:g}: variation and prediction residuals; $\epsilon={epsilon:g}$")
        finish(
            fig,
            output,
            f"variation_time_N{n:g}",
            "Supplement: W, corrected I and finite-N conditional residual B² at all recorded field snapshots. Bands are LOIO ranges, not confidence intervals. MSE=W+B²; I is not another prediction-error term. Negative corrections are retained.",
            captions,
        )


def terminal_variation(data, output, captions):
    """Manuscript-size CDF panels; no small-font pages imported from an atlas."""
    epsilons = data.plan["analysis_protocol"].get("confidence_radii", [0.4])
    at = data.plan["analysis_protocol"]["population_horizon_tau"]
    components = (
        ("process_variance", r"$W$"),
        ("initial_variance_corrected", r"$I$"),
        ("conditional_bias_squared_corrected", r"$\widehat{\mathrm{Err}}_{\rm mean}$"),
    )
    for metric, name in (("node_cdf", "node_cdf_terminal"), ("edge_cdf", "edge_cdf_terminal")):
        fig, axes = plt.subplots(3, len(epsilons), figsize=(7.1, 5.6), layout="constrained", squeeze=False)
        for col, epsilon in enumerate(epsilons):
            rows = [r for r in data.rows("population_variation.csv", epsilon) if matches(r, metric=metric, tau=at)]
            for row, (component, label) in enumerate(components):
                ax = axes[row, col]
                for idx in (0, 2):
                    for rule, ls in zip(RULES, ("-", "--")):
                        rs = sorted(
                            [
                                r
                                for r in rows
                                if matches(r, dynamics=rule, recommender=KERNELS[idx][0], steepness=KERNELS[idx][1])
                            ],
                            key=lambda r: r["population"],
                        )
                        ns = [r["population"] for r in rs]
                        ax.plot(ns, [r[component] for r in rs], "o" + ls, color=COLORS[idx], ms=2.5, lw=1.1)
                        ax.fill_between(
                            ns,
                            [r[component + "_loio_min"] for r in rs],
                            [r[component + "_loio_max"] for r in rs],
                            color=COLORS[idx],
                            alpha=0.1,
                        )
                ax.set_xscale("log", base=2)
                ns = sorted({r["population"] for r in rows})
                ax.set_xticks(ns, [f"{n:g}" for n in ns])
                ax.set_yscale("symlog", linthresh=1e-4)
                ax.axhline(0, color=".6", lw=0.6)
                ax.set_ylabel(label if col == 0 else "")
                if row == 0:
                    ax.set_title(rf"$\epsilon={epsilon:g}$")
                if row == 2:
                    ax.set_xlabel(r"Population $N$")
        decorate(axes)
        fig.legend(handles=condition_legend(), loc="outside lower center", ncol=4, frameon=False)
        caption = (
            f"Supplement. {metric.replace('_', ' ')} at tau={at:g}: rows W, corrected I and corrected "
            "mean squared conditional prediction residual. Columns are confidence radii. "
            "Shading is the LOIO range, "
            "not a confidence interval. Signed log axes retain negative corrections with a linear region "
            "at absolute values below 1e-4. Norm weights and the population protocol are unchanged."
        )
        finish(fig, output, name, caption, captions)


def numerical_controls(data, epsilon, output, captions):
    rows = data.rows("numerics.csv", epsilon)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.0), layout="constrained")
    for col, rule in enumerate(RULES):
        rs = [r for r in rows if r["dynamics"] == rule]
        controls = sorted({(r["bins"], r["quadrature"], r["dt"]) for r in rs})
        for row, (metric, label) in enumerate(
            (("relative_max", "Raw-energy maximum gap (%)"), ("mean_relative_change", "Residual-area change (%)"))
        ):
            matrix = np.full((len(controls), 4), np.nan)
            for i, (bins, q, dt) in enumerate(controls):
                for j, (rec, z, channel) in enumerate(
                    (
                        ("opinion_random", 4.0, "node"),
                        ("opinion_random", 4.0, "edge"),
                        ("structure_random_l0", 4.0, "node"),
                        ("structure_random_l0", 4.0, "edge"),
                    )
                ):
                    hits = [
                        r
                        for r in rs
                        if matches(r, bins=bins, quadrature=q, dt=dt, recommender=rec, steepness=z, channel=channel)
                    ]
                    if hits:
                        matrix[i, j] = 100 * hits[0][metric]
            ax = axes[row, col]
            if controls:
                heat = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto", cmap="YlOrRd")
                fig.colorbar(heat, ax=ax, label=label, shrink=0.8)
                ax.set(
                    xticks=range(4),
                    xticklabels=["Opinion4\nnode", "Opinion4\nedge", "Structure4\nnode", "Structure4\nedge"],
                    yticks=range(len(controls)),
                    yticklabels=[f"B={b:g}, Q={q:g}, dt={dt:g}" for b, q, dt in controls],
                )
                ax.tick_params(axis="x", labelsize=8)
            ax.set_title(rule.upper())
    decorate(axes)
    fig.suptitle(rf"Independent numerical controls; $\epsilon={epsilon:g}$")
    finish(
        fig,
        output,
        "numerical_controls",
        "Supplement: single-factor spatial, quadrature and physical-step controls. Endpoints and final fields belong to their own observed windows; these controls are separate from fixed-r small-update similarity.",
        captions,
    )


def plot(directory, output=None, *, network_dir=None, intuition_graph=None):
    from common.experiments.plans import read_plan

    plan = read_plan(Path(directory) / "plan.json")
    if "selection" in plan or plan["profile"] == "composed":
        from .exploration import plot as plot_experiments

        return plot_experiments(directory, output)
    if (Path(directory) / "analysis_manifest.json").exists() and "tables/solver_energy.csv" in json.loads(
        (Path(directory) / "analysis_manifest.json").read_text()
    ).get("tables", {}):
        from .exploration import plot as plot_experiments

        return plot_experiments(directory, output)
    data = Analysis(directory)
    intuition_data = data
    graph_mode = intuition_graph or ("restructured" if network_dir else "event")
    snapshot = None
    if graph_mode == "restructured":
        if network_dir is None:
            raise ValueError("snapshot field selection requires --network-dir from the network_snapshot task")
        snapshot = json.loads((Path(network_dir) / "network_manifest.json").read_text())
        intuition_data = Analysis(network_dir)
        p = snapshot["task"]["parameters"]
        protocol = data.plan["analysis_protocol"]
        if (
            not matches(
                p,
                dynamics="hk",
                recommender="opinion_random",
                steepness=4.0,
                epsilon=protocol["baseline_epsilon"],
                population=protocol["matched_population"],
                alpha=protocol["baseline_alpha"],
                ratio=protocol["population_ratio"],
            )
            or snapshot["tau"] != protocol["main_snapshot_tau"]
        ):
            raise ProtocolError("network snapshot parameters/time do not match the baseline intuition fields")
    output = Path(output).resolve() if output else data.root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    setup_paper_params()
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "figure.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    selected = topics(data.plan["profile"])
    baseline = data.plan["analysis_protocol"]["baseline_epsilon"]
    captions: dict[str, str] = {}
    for epsilon in data.plan["analysis_protocol"].get("confidence_radii", [baseline]):
        destination = output if epsilon == baseline else output / "supplementary" / f"epsilon_{epsilon:g}"
        destination.mkdir(parents=True, exist_ok=True)
        if "population" in selected or "network_snapshot" in selected:
            intuition(intuition_data if epsilon == baseline else data, epsilon, destination, captions)
        if "matched" in selected:
            for variant in ("v1", "v2"):
                matched(data, epsilon, destination, captions, variant=variant)
        if "population" in selected:
            render_population = population if epsilon == baseline else supplementary_population
            render_population(data, epsilon, destination, captions)
        supplement = destination if epsilon != baseline else output / "supplementary"
        supplement.mkdir(exist_ok=True)
        supplementary(data, epsilon, supplement, captions, selected)
        data.cache.clear()
    if "population" in selected:
        terminal_variation(data, output / "supplementary", captions)
    if "scaling" in selected:
        scaling(data, output, captions)
    if "recommendation" in selected:
        absolute_areas(data, output / "supplementary", captions)
        recommendation(data, output, captions)
        recommendation(data, output, captions, relative=True)
    selected_layouts = {}
    # These layouts document the frozen manuscript cohort; other profiles retain their own panels.
    if data.plan["plan_fingerprint"] == "7601b36253f6510e794abd24bfdabee9f19af00b2ae08829f31e30efecaf2cef":
        selected_names = (
            "mean_release.csv",
            "recommendation.csv",
            "conditional_means.csv",
            "matched_curves.csv",
            "population_structure.csv",
            "population_variation.csv",
            "population_outcomes.csv",
            "micro_branches.csv",
        )
        selected_tables = {name: data.rows(name, None) for name in selected_names}
        selected_layouts.update(render_selected(selected_tables, output, include={"matched", "recommendation"}))
        supplement = output / "supplementary"
        selected_layouts.update(
            render_selected(
                selected_tables, supplement, include={"response_factors", "structure", "variability"}
            )
        )
        for name, metadata in selected_layouts.items():
            destination = output if name in {"matched", "recommendation"} else supplement
            caption = metadata["caption"]
            (destination / (name + ".txt")).write_text(caption + "\n", encoding="utf-8")
            captions[str(destination / name)] = caption
    manifest = {
        "schema": 1,
        "selected_manuscript_layouts": selected_layouts,
        "plan_fingerprint": data.plan["plan_fingerprint"],
        "profile": data.plan["profile"],
        "display_style": {
            "data_strokes": 0.6,
            "filled_marker_radius": 0.55,
            "hollow_marker_radius": 0.65,
            "frame_tick_strokes": 0.75,
            "exposure_panel": "excluded from stroke scaling",
        },
        "intuition_panel": "finite-exposure schematic",
        "intuition_field_source": "network_snapshot" if snapshot else "main_analysis",
        "network_snapshot": {"manifest_sha256": sha(Path(network_dir) / "network_manifest.json"), **snapshot}
        if snapshot
        else None,
        "intuition_inputs": {
            "plan_fingerprint": intuition_data.plan["plan_fingerprint"],
            "analysis_manifest_sha256": sha(intuition_data.root / "analysis_manifest.json"),
            "inputs": intuition_data.used,
        },
        "research_topics": list(selected),
        "input_scope": "portable local CSV only; no raw path lookup, solver, bootstrap or fitting",
        "analysis_manifest_sha256": sha(data.root / "analysis_manifest.json"),
        "inputs": {**data.used, **data.bundle.used},
        "renderer_sources": {
            str(path.relative_to(Path(__file__).resolve().parents[3])): sha(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("figure_style.py"),
                Path(__file__).with_name("selected_figures.py"),
                Path(inspect.getfile(setup_paper_params)),
                Path(inspect.getfile(save)),
                Path(__file__).with_name("network_snapshot.py"),
            )
        },
        "figures": [str(Path(p).relative_to(output)) + ".pdf" for p in sorted(captions)],
        "output_sha256": {
            str(Path(p).relative_to(output)) + ext: sha(Path(p + ext))
            for p in sorted(captions)
            for ext in (".pdf", ".png", ".txt")
        },
        "captions": {str(Path(k).relative_to(output)): v for k, v in captions.items()},
        "smoke_is_scientific_evidence": False,
        "smoke": is_smoke(data.plan["profile"]),
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(data.root / "figure_manifest.json", manifest)
    return output
