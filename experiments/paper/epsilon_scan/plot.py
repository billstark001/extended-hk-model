import argparse
from pathlib import Path
from typing import Iterable, TypeVar

import numpy as np

import experiments.paper.scenarios as cfg
from common.plotting import plt_figure, plt_save_and_close, setup_paper_params
from experiments.paper.analysis.records import ScenarioStatistics
from experiments.paper.analysis.selection import read_statistics, select_statistics
from experiments.paper.paths import EPSILON_SCAN_OUTPUT

T = TypeVar("T")
T1 = TypeVar("T1")
T2 = TypeVar("T2")


rs_keys = list(cfg.GRADATION_RECOMMENDATIONS)
tw_keys = list(cfg.REPOST_AXIS)


setup_paper_params()


short_progress_bar = "{l_bar}{bar:10}{r_bar}{bar:-10b}"


def _():
    pass


def get_random_stats(
    session: Iterable[ScenarioStatistics],
    decay: float | None = None,
    rewiring: float | None = None,
    retweet: float | None = None,
):
    full_data_selector: Iterable[ScenarioStatistics] = select_statistics(
        session,
        lambda row: row.name.startswith("s_eps"),
        lambda row: row.recsys_type == "Random",
        *(
            x
            for x in (
                (lambda row: row.decay == decay) if decay is not None else None,
                (lambda row: row.rewiring == rewiring) if rewiring is not None else None,
                (lambda row: row.repost_rate == retweet) if retweet is not None else None,
            )
            if x is not None
        ),
    )
    return list(full_data_selector)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the original tolerance scan.")
    parser.add_argument("--database", type=Path, action="append", help="Statistics SQLite input; repeat to read multiple databases.")
    parser.add_argument("--origin", action="append", help="Repeat to explicitly pool named sources.")
    parser.add_argument("--analysis-id", action="append", help="Analysis revision to include; repeat to select multiple revisions.")
    parser.add_argument("--output", type=Path, default=EPSILON_SCAN_OUTPUT.resolve())
    args = parser.parse_args(argv)
    stats_session = read_statistics(args.database, mode="epsilon", origins=args.origin, analysis_id=args.analysis_id)

    stats = get_random_stats(stats_session)

    all_epsilon_vals = set(x.tolerance for x in stats)
    vals = {x: [] for x in sorted(list(all_epsilon_vals))}
    for x in stats:
        vals[x.tolerance].append((x.pathway_integral, x.last_community_count, x.last_opinion_peak_count))

    plt_x = np.array(list(vals.keys()))
    plt_ig_avg, plt_cm_avg, plt_cp_avg, plt_ig_std, plt_cm_std, plt_cp_std = (
        np.array([(np.mean(v, axis=0), np.std(v, axis=0)) for v in vals.values()]).reshape(-1, 6).T
    )

    fig, axes = plt_figure(n_row=1, n_col=3)
    (ax1, ax2, ax3) = axes

    ax1.errorbar(plt_x, plt_ig_avg, yerr=plt_ig_std, zorder=1)
    ax2.errorbar(plt_x, plt_cm_avg, yerr=plt_cm_std, zorder=1)
    ax3.errorbar(plt_x, plt_cp_avg, yerr=plt_cp_std, zorder=1)

    ax1.scatter(plt_x, plt_ig_avg, marker="x", c="black", zorder=2)
    ax2.scatter(plt_x, plt_cm_avg, marker="x", c="black", zorder=2)
    ax3.scatter(plt_x, plt_cp_avg, marker="x", c="black", zorder=2)

    for ax in axes:
        ax.grid(True)
        ax.set_xlabel(r"tolerance ($\epsilon$)")

    ax1.set_title(r"(a) $I_w$", loc="left")
    ax2.set_title(r"(b) #community (Leiden)", loc="left")
    ax3.set_title(r"(c) #peaks", loc="left")

    figure_dir = args.output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt_save_and_close(fig, str(figure_dir / "f_eps_select"))


if __name__ == "__main__":
    main()
