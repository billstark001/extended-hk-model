import argparse
from pathlib import Path
from typing import Iterable, TypeVar

import numpy as np

import experiments.paper.scenarios as cfg
from common.plotting import plt_figure, plt_save_and_close, setup_paper_params
from experiments.paper.analysis.records import ScenarioStatistics
from experiments.paper.analysis.selection import read_statistics, select_statistics
from experiments.paper.paths import REPLICATE_OUTPUT

T = TypeVar("T")
T1 = TypeVar("T1")
T2 = TypeVar("T2")


rs_keys = list(cfg.GRADATION_RECOMMENDATIONS)
tw_keys = list(cfg.REPOST_AXIS)


setup_paper_params()


short_progress_bar = "{l_bar}{bar:10}{r_bar}{bar:-10b}"


def get_random_stats(
    session: Iterable[ScenarioStatistics],
    decay: float | None = None,
    rewiring: float | None = None,
    retweet: float | None = None,
):
    full_data_selector: Iterable[ScenarioStatistics] = select_statistics(
        session,
        lambda row: row.name.startswith("s_rep"),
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


def piecewise_linear_integral_trapz(x: np.ndarray, y: np.ndarray, a: float, b: float):
    # Normalize the interval orientation.
    if a > b:
        a, b = b, a

    # Include interval endpoints.
    x_new = np.sort(np.concatenate([x, [a, b]]))
    y_new = np.interp(x_new, x, y, left=0, right=1)

    # Keep points inside the interval.
    mask = (x_new >= a) & (x_new <= b)
    x_new = x_new[mask]
    y_new = y_new[mask]

    # Integrate the clipped curve.
    return np.trapz(y_new, x_new)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the original replication comparison.")
    parser.add_argument("--database", type=Path, action="append", help="Statistics SQLite input; repeat to read multiple databases.")
    parser.add_argument("--origin", action="append", help="Repeat to explicitly pool named sources.")
    parser.add_argument("--analysis-id", action="append", help="Analysis revision to include; repeat to select multiple revisions.")
    parser.add_argument("--output", type=Path, default=REPLICATE_OUTPUT.resolve())
    args = parser.parse_args(argv)
    stats_session = read_statistics(args.database, mode="replicate", origins=args.origin, analysis_id=args.analysis_id)

    stats = get_random_stats(stats_session)

    all_epsilon_vals = set(x.recsys_type for x in stats)
    vals = {x: [] for x in sorted(list(all_epsilon_vals))}
    for x in stats:
        vals[x.recsys_type].append((x.pathway_integral, x.last_community_count, x.last_opinion_peak_count, x.triads))

    plt_x = np.array(list(vals.keys()))
    plt_ig_avg, plt_cm_avg, plt_cp_avg, plt_ti_avg, plt_ig_std, plt_cm_std, plt_cp_std, plt_ti_std = (
        np.array([(np.mean(v, axis=0), np.std(v, axis=0)) for v in vals.values()]).reshape(-1, 8).T
    )

    fig, axes = plt_figure(n_row=1, n_col=4, hw_ratio=2 / 1, total_width=10)

    (ax1, ax2, ax3, ax4) = axes

    ax1.bar(plt_x, plt_ig_avg, yerr=plt_ig_std, color="skyblue", edgecolor="black", alpha=0.5)
    ax2.bar(plt_x, plt_cm_avg, yerr=plt_cm_std, color="skyblue", edgecolor="black", alpha=0.5)
    ax3.bar(plt_x, plt_cp_avg, yerr=plt_cp_std, color="skyblue", edgecolor="black", alpha=0.5)
    ax4.bar(plt_x, plt_ti_avg, yerr=plt_ti_std, color="skyblue", edgecolor="black", alpha=0.5)

    ax1.set_title(r"(a) $I_w$", loc="left")
    ax2.set_title(r"(b) #community", loc="left")
    ax3.set_title(r"(c) #peaks", loc="left")
    ax4.set_title(r"(d) #triads", loc="left")

    for ax in axes:
        ax.grid(True)
        ax.set_xticklabels(plt_x, rotation=45)

    fig.tight_layout()
    figure_dir = args.output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt_save_and_close(fig, str(figure_dir / "f_replicate_zignani"))


if __name__ == "__main__":
    main()
