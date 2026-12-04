import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TypeVar

import numpy as np

from common.plotting import plt_figure, plt_save_and_close, setup_paper_params
from ehk.analysis.records import ScenarioStatistics
from ehk.analysis.selection import read_statistics, select_statistics
from experiments.paper.paths import NETWORK_STRUCTURE_OUTPUT

T = TypeVar("T")
T1 = TypeVar("T1")
T2 = TypeVar("T2")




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


METRICS = ("pathway_integral", "last_community_count", "last_opinion_peak_count", "triads")
STEP_LIMIT = 20_000


@dataclass(frozen=True)
class ClosureSummary:
    history: int | None
    algorithm: str | None
    n: int
    means: tuple[float | None, ...]
    stds: tuple[float | None, ...]
    at_limit: int | None


def summarize_statistics(stats: Iterable[ScenarioStatistics]) -> list[ClosureSummary]:
    """Summarize each recorded history/algorithm group without inferring missing fields.

    Means and population SDs use the same rows for every output. A metric or
    limit count with missing observations remains unavailable for that group.
    """
    groups: dict[tuple[int | None, str | None], list[ScenarioStatistics]] = {}
    for row in stats:
        groups.setdefault((row.post_retain_count, row.recsys_type), []).append(row)
    summaries = []
    for (history, algorithm), rows in sorted(
        groups.items(), key=lambda item: (
            item[0][0] is None, item[0][0] if item[0][0] is not None else 0,
            item[0][1] is None, item[0][1] or "",
        ),
    ):
        means, stds = [], []
        for metric in METRICS:
            values = [getattr(row, metric) for row in rows]
            if any(value is None for value in values):
                means.append(None)
                stds.append(None)
            else:
                means.append(float(np.mean(values)))
                stds.append(float(np.std(values, ddof=0)))
        at_limit = None if any(row.step is None for row in rows) else sum(
            row.step >= STEP_LIMIT for row in rows
        )
        summaries.append(ClosureSummary(history, algorithm, len(rows), tuple(means), tuple(stds), at_limit))
    return summaries


def _latex_text(value: str) -> str:
    escapes = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(escapes.get(character, character) for character in " ".join(value.split()))


def write_table(summaries: Iterable[ClosureSummary], output: Path) -> Path:
    """Write a booktabs tabular only; the caller owns its caption and label."""
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"$k_h$ & Algorithm & $I_w$ & Communities & Peaks & Closed triads & At limit \\",
             r"\midrule"]
    for summary in summaries:
        cells = [str(summary.history) if summary.history is not None else "--",
                 _latex_text(summary.algorithm) if summary.algorithm is not None else "--"]
        for mean, std, precision in zip(summary.means, summary.stds, (5, 2, 2, 2), strict=True):
            cells.append("--" if mean is None or std is None else
                         f"${mean:.{precision}f} \\pm {std:.{precision}f}$")
        cells.append(str(summary.at_limit) if summary.at_limit is not None else "--")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def _plot_summary(summaries: list[ClosureSummary], destination: Path):
    labels = np.array([row.algorithm if row.algorithm is not None else "Unavailable" for row in summaries])
    means = np.array([row.means for row in summaries], dtype=float)
    stds = np.array([row.stds for row in summaries], dtype=float)
    fig, axes = plt_figure(n_row=1, n_col=4, hw_ratio=2 / 1, total_width=10)
    for index, (axis, title) in enumerate(zip(
        axes, (r"(a) $I_w$", r"(b) #community", r"(c) #peaks", r"(d) #triads"), strict=True,
    )):
        axis.bar(labels, means[:, index], yerr=stds[:, index],
                 color="skyblue", edgecolor="black", alpha=0.5)
        axis.set_title(title, loc="left")
        axis.grid(True)
        axis.set_xticks(range(len(labels)), labels, rotation=45)
    fig.tight_layout()
    plt_save_and_close(fig, str(destination))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render the closure comparison and export its LaTeX table.")
    parser.add_argument("--database", type=Path, action="append", help="Statistics SQLite input; repeat to read multiple databases.")
    parser.add_argument("--origin", action="append", help="Repeat to explicitly pool named sources.")
    parser.add_argument("--analysis-id", action="append", help="Analysis revision to include; repeat to select multiple revisions.")
    parser.add_argument("--output", type=Path, default=NETWORK_STRUCTURE_OUTPUT.resolve())
    parser.add_argument("--table-only", action="store_true", help="Export the history/algorithm table without rendering figures.")
    args = parser.parse_args(argv)
    stats_session = read_statistics(args.database, mode="replicate", origins=args.origin, analysis_id=args.analysis_id)

    stats = get_random_stats(stats_session)

    summaries = summarize_statistics(stats)
    if not summaries:
        raise ValueError("no closure-comparison statistics match the selected cohort")
    write_table(summaries, args.output / "tables" / "t_closure_comparison.tex")
    if args.table_only:
        return
    figure_dir = args.output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    histories = list(dict.fromkeys(row.history for row in summaries))
    for history in histories:
        suffix = "" if len(histories) == 1 else f"_kh{history if history is not None else 'unavailable'}"
        _plot_summary([row for row in summaries if row.history == history],
                      figure_dir / f"f_replicate_zignani{suffix}")


if __name__ == "__main__":
    main()
