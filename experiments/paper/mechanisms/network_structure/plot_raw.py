"""Render the design-pooled bars alongside explicit Opinion-history controls."""

import argparse
from functools import partial
from pathlib import Path

from common.plotting import plt_figure, plt_save_and_close, setup_paper_params
from ehk.analysis.selection import descriptive_iw_cutoff, read_statistics
from ehk.analysis.locations import resolve_statistics_databases
from experiments.paper.paths import NETWORK_STRUCTURE_OUTPUT
from experiments.paper.mechanisms.network_structure.bar_plot import apply_figure5_axis, plot_grouped_bars, write_bar_caption
from experiments.paper.mechanisms.network_structure.grouped_summary import HISTORY_SCOPES, _metrics, history_in_scope

setup_paper_params()


k_filters_1 = [
    (lambda row: row.recsys_type == "StructureM9", lambda row: row.repost_rate == 0),
    (lambda row: row.recsys_type == "StructureM9", lambda row: row.repost_rate != 0),
    (lambda row: row.recsys_type == "OpinionM9", lambda row: row.repost_rate == 0),
    (lambda row: row.recsys_type == "OpinionM9", lambda row: row.repost_rate != 0),
]
k_filters_1 = [(*filters, lambda row: history_in_scope(row.recsys_type, row.post_retain_count, "original-design"))
               for filters in k_filters_1]

k_labels_1 = ["St, !R", "St, R", "Op, !R", "Op, R"]

k_filters_2 = [
    (
        lambda row: row.recsys_type == "OpinionM9",
        lambda row: row.post_retain_count == 0,
        lambda row: row.repost_rate == 0,
    ),
    (
        lambda row: row.recsys_type == "OpinionM9",
        lambda row: row.post_retain_count == 2,
        lambda row: row.repost_rate == 0,
    ),
    (
        lambda row: row.recsys_type == "OpinionM9",
        lambda row: row.post_retain_count == 6,
        lambda row: row.repost_rate == 0,
    ),
    (
        lambda row: row.recsys_type == "OpinionM9",
        lambda row: row.post_retain_count == 0,
        lambda row: row.repost_rate != 0,
    ),
    (
        lambda row: row.recsys_type == "OpinionM9",
        lambda row: row.post_retain_count == 2,
        lambda row: row.repost_rate != 0,
    ),
    (
        lambda row: row.recsys_type == "OpinionM9",
        lambda row: row.post_retain_count == 6,
        lambda row: row.repost_rate != 0,
    ),
]

k_labels_2 = ["k=0, !R", "k=2", "k=6", "k=0, R", "k=2", "k=6"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, action="append", help="Statistics SQLite input; repeat to read multiple databases.")
    parser.add_argument("--origin", action="append", help="Repeat to explicitly pool named sources.")
    parser.add_argument("--analysis-id", action="append", help="Analysis revision to include; repeat to select multiple revisions.")
    parser.add_argument("--output", type=Path, default=NETWORK_STRUCTURE_OUTPUT.resolve())
    parser.add_argument("--cutoff", type=float)
    parser.add_argument("--history-scope", choices=HISTORY_SCOPES, default="original-design")
    args = parser.parse_args(argv)
    databases = resolve_statistics_databases(args.database)
    session = read_statistics(databases, mode="gradation", origins=args.origin, analysis_id=args.analysis_id)
    cutoff = descriptive_iw_cutoff() if args.cutoff is None else args.cutoff
    scoped = [row for row in session if history_in_scope(row.recsys_type, row.post_retain_count, args.history_scope)]
    # The fifth panel is a history control, including when the other panels use zero.
    plot_matched = partial(plot_grouped_bars, records=scoped, cutoff=cutoff,
                           category_filters=k_filters_1, category_labels=k_labels_1)
    plot_history = partial(plot_grouped_bars, records=session, cutoff=cutoff,
                           category_filters=k_filters_2, category_labels=k_labels_2)

    fig, axes = plt_figure(n_row=2, n_col=3, constrained_layout=False)
    ax1, ax2 = axes[0][0], axes[0][1]
    ax3, ax4, ax5 = axes[1][0], axes[1][1], axes[1][2]

    axes[0][2].set_visible(False)

    # Use exactly the same four metric definitions as the formal Figure 5.
    evaluated = {(row.origin, row.name): _metrics(row) for row in session}

    def metric(name):
        return lambda row: evaluated[(row.origin, row.name)][name]

    f_ev_count = metric("rewiring_events")
    f_ev_step = metric("normalized_rewiring_time")
    f_auc_subj_pol_index = metric("subjective_index_auc")
    f_triads = metric("closed_triads")

    data_1 = plot_matched(ax1, metric=f_ev_count, plot_title="Event Count")
    ax1.set_title("(a) #rewiring events", loc="left")
    ax1.grid(True, linestyle="--", alpha=0.5)

    data_2 = plot_matched(ax2, metric=f_ev_step, plot_title="Event Step")
    ax2.set_title("(b) norm. occurrence time", loc="left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    data_3 = plot_matched(ax3, f_auc_subj_pol_index, plot_title="AUC of Subjective Polarization Index")
    ax3.set_title(r"(c) AUC of $I_s$", loc="left")
    ax3.grid(True, linestyle="--", alpha=0.5)

    data_4 = plot_matched(ax4, metric=f_triads, plot_title="Triads")
    ax4.set_title("(d) #triads", loc="left")
    ax4.grid(True, linestyle="--", alpha=0.5)

    data_5 = plot_history(ax5, metric=f_triads, plot_title="Triads (Opinion)")
    ax5.set_title("(e) #triads, Op.", loc="left")
    ax5.grid(True, linestyle="--", alpha=0.5)

    for axis, name in (
        (ax1, "rewiring_events"),
        (ax2, "normalized_rewiring_time"),
        (ax3, "subjective_index_auc"),
        (ax4, "closed_triads"),
        (ax5, "closed_triads"),
    ):
        apply_figure5_axis(axis, name)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.83, .75), frameon=False)
    fig.tight_layout()
    output = args.output / "zero" if args.history_scope == "zero" else args.output
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt_save_and_close(fig, str(figure_dir / "f_grad_index_interpret_raw"))
    details = [*[f"statistics_database: {path}" for path in databases],
               f"Panels a-d history scope: {args.history_scope}; selected n={len(scoped)}. "
               "StructureM9 kh=0; OpinionM9 kh=0" + (",2,6." if args.history_scope == "original-design" else "."),
               "Panel e always shows separate OpinionM9 kh=0/2/6 history controls from the available sources.",
               "Each run has weight one; pooled conditions follow observed counts. Comparisons are design-set means, not paired effects."]
    write_bar_caption(figure_dir / "f_grad_index_interpret_raw", session, cutoff,
                      details + data_1 + data_2 + data_3 + data_4 + data_5)

    with (figure_dir / "f_grad_index_interpret_raw_data.txt").open("w", encoding="utf-8") as f:
        f.write(f"Available runs: {len(session)}; panels a-d scope: {args.history_scope}; "
                f"descriptive I_w cutoff: {cutoff:g}; counts=low/high\n")
        for line in data_1 + data_2 + data_3 + data_4 + data_5:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
