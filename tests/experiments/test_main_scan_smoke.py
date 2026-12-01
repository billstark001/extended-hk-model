"""The bounded cohort retains every policy/history and repost treatment."""
from collections import Counter

import pytest

from experiments.paper.main_scan import design
from experiments.paper.main_scan.smoke import POINTS, SEED_NAMESPACE, smoke_plan


def test_main_scan_smoke_covers_three_points_and_all_treatments():
    plan = smoke_plan()
    assert len(plan.tasks) == 48
    expected = {(point, p, rec) for point in POINTS for p in design.REPOST_AXIS
                for rec in design.GRADATION_RECOMMENDATIONS}
    assert {((t.coordinates.influence, t.coordinates.rewiring), t.coordinates.repost,
             t.coordinates.recommendation) for t in plan.tasks} == expected
    assert Counter(t.metadata.NodeCount for t in plan.tasks) == {500: 48}
    assert all(t.metadata.MaxSimulationStep == 2048 and t.coordinates.replicate == 0 for t in plan.tasks)


def test_bounded_horizon_preserves_initialization_and_original_design():
    originals = {t.id: t for t in design.execution_tasks(seed_namespace=SEED_NAMESPACE)}
    for task in smoke_plan(horizon=64).tasks:
        assert task.metadata.RNG == originals[task.id].metadata.RNG
        assert originals[task.id].metadata.MaxSimulationStep == 20000
        assert task.metadata.MaxSimulationStep == 64


@pytest.mark.parametrize('horizon', [True, 0, 15, 16.5])
def test_invalid_horizon_rejected(horizon):
    with pytest.raises(ValueError):
        smoke_plan(horizon=horizon)
