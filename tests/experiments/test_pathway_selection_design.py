"""The complete threshold cohort can be constructed without a frozen data selection."""

from itertools import product

import pytest

from experiments.paper.main_scan.design import INFLUENCE_AXIS, REPOST_AXIS, REWIRING_AXIS
from experiments.paper.validation.pathway_metrics.collection import load_selection
from experiments.paper.validation.pathway_metrics.report import coverage, design_cells
from experiments.paper.validation.pathway_metrics.selection import main, selection


def test_complete_512_selection_is_source_defined_and_outcome_free(tmp_path):
    value = main(
        ["--origin", "new-observations", "--analysis-id", "canonical-new", "--output", str(tmp_path / "selection.json")]
    )
    identities = load_selection(tmp_path / "selection.json")
    assert len(identities) == len(set(identities)) == 512
    assert {row.origin for row in identities} == {"new-observations"}
    assert all(row.name.startswith("s_grad_sim0_") for row in identities)
    assert {row.name.rsplit("_", 1)[-1] for row in identities} == {"st", "op0"}
    assert set(design_cells(value["design"])) == set(product(INFLUENCE_AXIS, REWIRING_AXIS, REPOST_AXIS))
    marginals = coverage([], value["design"], {(row.origin, row.name) for row in identities})
    assert all(row["completed_n"] == 0 for row in marginals)
    assert {row["selected_n"] for row in marginals if row["dimension"] == "algorithm"} == {256}
    # The freeze operation is idempotent and does not need primary databases.
    assert (
        main(
            [
                "--origin",
                "new-observations",
                "--analysis-id",
                "canonical-new",
                "--output",
                str(tmp_path / "selection.json"),
            ]
        )
        == value
    )


def test_repeat_is_an_explicit_design_choice_not_a_best_result():
    first = selection("new", "canonical", replicate=0)
    second = selection("new", "canonical", replicate=1)
    assert first["design"] == second["design"]
    assert {row["name"].replace("_sim0_", "_sim1_") for row in first["tasks"]} == {
        row["name"] for row in second["tasks"]
    }


@pytest.mark.parametrize("replicate", (-1, 12, True))
def test_undefined_repeat_is_rejected(replicate):
    with pytest.raises(ValueError):
        selection("new", "canonical", replicate=replicate)
