"""Render plateau-duration maps from saved mean-curve diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from common.io.atomic import atomic_path
from common.io.json import atomic_json, sha
from common.io.references import portable_path, resolve_path, source_hashes
from experiments.paper.main_scan.activity_platform import design
from experiments.paper.main_scan.activity_platform.design import AXIS, PS

KEYS = ["slice", "alpha", "q", "p", "policy", "metric"]
PANELS = (("StructureM9", "R"), ("StructureM9", "V"), ("OpinionM9", "R"), ("OpinionM9", "V"))
REPO_ROOT = Path(__file__).resolve().parents[4]


def load(path, *, burnin=0, tolerance=0.2):
    """Select one rule, requiring one record per metric and policy/parameter cell."""
    frame = pd.read_csv(path)
    required = set(
        KEYS
        + [
            "burnin",
            "tolerance",
            "block_width",
            "persistence_blocks",
            "minimum_span",
            "status",
            "observed_stable_span",
            "right_censored",
        ]
    )
    if not required.issubset(frame):
        raise ValueError(f"missing plateau fields: {sorted(required - set(frame))}")
    frame = frame[(frame.burnin == burnin) & np.isclose(frame.tolerance, tolerance)].copy()
    expected = {
        (s, a, (a if s == "diagonal" else AXIS[7 - i]), p, policy, metric)
        for s in ("diagonal", "antidiagonal")
        for i, a in enumerate(AXIS)
        for p in PS
        for policy, metric in PANELS
    }
    actual = set(frame[KEYS].itertuples(index=False, name=None))
    if actual != expected or frame.duplicated(KEYS).any():
        raise ValueError("expected 16 pairs x 4 p x 2 algorithms x 2 metrics for one rule")
    for column in ("block_width", "persistence_blocks", "minimum_span"):
        if frame[column].nunique() != 1 or frame[column].iloc[0] < 1:
            raise ValueError("a duration map requires one consistent positive time-resolution rule")
    if not frame.right_censored.isin([True, False]).all():
        raise ValueError("right_censored must contain booleans")
    return frame


def duration_map(frame, *, title="Early activity plateaus: all 16 parameter pairs and four repost rates"):
    """Return the map figure and cell-status counts without writing files."""
    pairs = [("diagonal", x, x) for x in AXIS]
    pairs += [("antidiagonal", a, q) for a, q in zip(AXIS, reversed(AXIS))]
    lookup = {tuple(row[k] for k in KEYS): row for row in frame.to_dict("records")}
    block_width = int(frame.block_width.iloc[0])
    persistence = int(frame.persistence_blocks.iloc[0])
    minimum_span = int(frame.minimum_span.iloc[0])
    tolerance = float(frame.tolerance.iloc[0])
    burnin = int(frame.burnin.iloc[0])
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 8.4), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.92, bottom=0.16, top=0.87, wspace=0.2)
    maximum_span = frame.observed_stable_span.max()
    maximum = max(4096, minimum_span * 2, float(maximum_span) if pd.notna(maximum_span) else 0)
    norm = LogNorm(vmin=minimum_span, vmax=maximum)
    cmap = matplotlib.colormaps["YlGnBu"]
    counts = dict(quasi_plateau=0, right_censored=0, early_transition=0, irregular=0, with_excursions=0, other=0)
    for ax, (policy, metric) in zip(axes, PANELS):
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(15.5, -0.5)
        ax.set_xticks(range(4), [f"{p:g}" for p in PS])
        ax.set_xlabel("Repost probability p", fontsize=9)
        ax.set_title(f"{'Structure' if policy == 'StructureM9' else 'Opinion'}: {metric}(t)", fontsize=11, pad=10)
        ax.set_yticks(range(16))
        ax.axhline(7.5, color=".4", lw=1.2)
        for i, (section, alpha, q) in enumerate(pairs):
            for j, p in enumerate(PS):
                row = lookup[(section, alpha, q, p, policy, metric)]
                status, span, censored = row["status"], row["observed_stable_span"], bool(row["right_censored"])
                valid = str(status).startswith("quasi_plateau") and pd.notna(span) and span >= minimum_span
                color, label, ink = "#eeeeee", "NA", ".4"
                if valid:
                    counts["quasi_plateau"] += 1
                    counts["right_censored"] += int(censored)
                    color = cmap(norm(float(span)))
                    label = (">=" if censored else "") + str(int(span))
                    excursions = row.get("isolated_outside_blocks", 0)
                    if pd.notna(excursions) and excursions > 0:
                        label += "*"
                        counts["with_excursions"] += 1
                    ink = "white" if norm(float(span)) > 0.57 else "#17202a"
                elif status == "early_transition":
                    counts["early_transition"] += 1
                    label = f"<{minimum_span}"
                elif status in ("nonpersistent_excursions", "weak_irregular_prefix"):
                    counts["irregular"] += 1
                    label = "irreg."
                else:
                    counts["other"] += 1
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor="white", lw=1.1))
                ax.text(j, i, label, ha="center", va="center", color=ink, fontsize=7.2 if len(label) > 4 else 8)
        ax.tick_params(axis="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticklabels(
        [f"{'D' if s == 'diagonal' else 'A'}{i % 8 + 1}   ({a:g}, {q:g})" for i, (s, a, q) in enumerate(pairs)],
        fontsize=8.5,
    )
    axes[0].set_ylabel("Slice / (alpha, q)", fontsize=10, labelpad=12)
    fig.suptitle(title, fontsize=13, y=0.965)
    fig.text(
        0.545,
        0.91,
        "Observed stable duration in native update rounds (initial full cohort only)",
        ha="center",
        fontsize=10,
    )
    cax = fig.add_axes((0.94, 0.245, 0.016, 0.54))
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    ticks = []
    value = minimum_span
    while value <= maximum:
        ticks.append(value)
        value *= 2
    cb.set_ticks(ticks, labels=[str(t) for t in ticks])
    cb.ax.tick_params(labelsize=8)
    fig.text(
        0.54,
        0.095,
        f"D: diagonal; A: antidiagonal. Rule: {block_width}-round blocks; +/-{tolerance:.0%}; "
        f"{persistence}-block exits; minimum {minimum_span} rounds; start t={burnin}.",
        ha="center",
        fontsize=8.5,
    )
    fig.text(
        0.54,
        0.065,
        f">= means no confirmed exit before the horizon or first loss of initial-cohort support; "
        f"<{minimum_span} is brief/unresolved.",
        ha="center",
        fontsize=8.5,
    )
    fig.text(
        0.54,
        0.035,
        "* = isolated excursions; irreg. = irregular stable prefix; NA = insufficient/zero reference.",
        ha="center",
        fontsize=8.5,
    )
    return fig, counts


def render(input_path, output, *, burnin=0, tolerance=0.2, title=None):
    """Render PNG/SVG and a portable input/producer/output receipt at output stem."""
    source = resolve_path(input_path, base=Path.cwd())
    if source.is_dir():
        source = source / "mean_platform_diagnostics.csv"
    output = Path(output).expanduser().resolve()
    source_hash = sha(source)
    code_files = [Path(__file__), Path(design.__file__)]
    code_hashes = source_hashes(code_files, root=REPO_ROOT)
    frame = load(source, burnin=burnin, tolerance=tolerance)
    source_ref = portable_path(source, base=output.parent)
    figure, counts = duration_map(frame, **({"title": title} if title is not None else {}))
    outputs = {}
    try:
        for extension in ("png", "svg"):
            path = output.with_suffix("." + extension)
            with atomic_path(path) as temporary:
                figure.savefig(temporary, format=extension, dpi=180, facecolor="white")
            outputs[portable_path(path, base=output.parent)] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    finally:
        plt.close(figure)
    if sha(source) != source_hash or source_hashes(code_files, root=REPO_ROOT) != code_hashes:
        raise ValueError("diagnostic or producer changed while rendering")
    receipt = {
        "schema": "ehk-activity-plateau-map-v2",
        "path_base": "receipt-directory",
        "source": source_ref,
        "source_sha256": source_hash,
        "source_code": code_hashes,
        "cells": len(frame),
        "tolerance": tolerance,
        "burnin": burnin,
        "block_width": int(frame.block_width.iloc[0]),
        "persistence_blocks": int(frame.persistence_blocks.iloc[0]),
        "minimum_span": int(frame.minimum_span.iloc[0]),
        "counts": counts,
        "outputs": outputs,
    }
    atomic_json(output.with_suffix(".json"), receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Diagnostics directory or mean_platform_diagnostics CSV")
    parser.add_argument("--output", type=Path, required=True, help="Output stem for PNG/SVG/JSON")
    parser.add_argument("--burnin", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.2)
    parser.add_argument("--title")
    args = parser.parse_args(argv)
    receipt = render(args.input, args.output, burnin=args.burnin, tolerance=args.tolerance, title=args.title)
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    main()
