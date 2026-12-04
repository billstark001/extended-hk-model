"""Fresh repetitions need not reproduce a historical count of consensus outcomes."""

from copy import deepcopy
from itertools import product

import pytest

from experiments.paper_theory.evidence import selected_figures as figures


def _tables(near_groups):
    outcomes, predictions = [], []
    conditions = list(product(("hk", "deffuant"), ("random", "opinion_random"), (250, 500, 1000, 2000), range(4)))
    for index, (rule, rec, population, initial) in enumerate(conditions):
        identity = dict(
            dynamics=rule,
            recommender=rec,
            steepness=1 if rec == "random" else 4,
            population=population,
            initial=initial,
        )
        for branch in range(4):
            near = index < near_groups and branch == 0
            variance = 1e-10 if near else 0.02 + branch / 100
            outcomes.append(
                dict(**identity, branch=branch, epsilon=0.4, tau=120, near_consensus_1e8=str(near), variance=variance)
            )
            predictions.append(
                dict(
                    **identity,
                    branch=branch,
                    epsilon=0.4,
                    ratio=2,
                    bins=161,
                    quadrature=33,
                    horizon_tau=120,
                    micro_variance=variance,
                    pair_variance=0.04,
                )
            )
    structure = []
    for rule, rec, population, metric in product(
        ("hk", "deffuant"),
        ("random", "opinion_random"),
        (250, 500, 1000, 2000),
        ("opinion_variance", "excess_concordance"),
    ):
        structure.append(
            dict(
                dynamics=rule,
                recommender=rec,
                steepness=1 if rec == "random" else 4,
                population=population,
                metric=metric,
                epsilon=0.2,
                tau=120,
                mean=0.1,
                lower=0.08,
                upper=0.12,
                signed_bias=0.01,
            )
        )
    return {
        "population_outcomes.csv": outcomes,
        "micro_branches.csv": predictions,
        "population_structure.csv": structure,
    }


@pytest.mark.parametrize("near_groups", (0, 1, 3, 7))
def test_selection_retains_every_branch_without_requiring_six_historical_outcomes(near_groups):
    tables = _tables(near_groups)
    groups, outcomes = figures.selected_outcomes(tables)
    assert len(groups) == near_groups
    assert len(outcomes) == 4 * near_groups
    assert sum(row["near_consensus"] == "True" for row in outcomes) == near_groups
    assert all(
        row["micro_variance"] == (1e-10 if row["branch"] == 0 else 0.02 + row["branch"] / 100) for row in outcomes
    )


@pytest.mark.parametrize("mutation", ("missing", "duplicate", "variance"))
def test_fresh_selection_still_rejects_incomplete_or_inconsistent_scientific_inputs(mutation):
    tables = deepcopy(_tables(1))
    if mutation == "missing":
        tables["population_outcomes.csv"].pop()
    elif mutation == "duplicate":
        tables["population_outcomes.csv"][-1] = tables["population_outcomes.csv"][0]
    else:
        tables["micro_branches.csv"][0]["micro_variance"] = 0.5
    with pytest.raises(ValueError):
        figures.selected_outcomes(tables)


@pytest.mark.parametrize("near_groups", (0, 1, 7))
def test_structure_renders_empty_or_new_outcome_counts_with_truthful_caption(tmp_path, near_groups):
    result = figures.render(_tables(near_groups), tmp_path, include={"supp_structure"})["supp_structure"]
    assert result["selected_initial_groups"] == near_groups
    assert result["selected_processes"] == 4 * near_groups
    assert result["near_consensus_processes"] == near_groups
    assert (tmp_path / "supp_structure.pdf").stat().st_size > 1000
    assert (tmp_path / "supp_structure.png").stat().st_size > 1000
    lines = (tmp_path / "selected_process_outcomes.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 4 * near_groups
    assert "micro_variance" in lines[0]
