"""Small reruns pair initialization without changing archived task declarations."""

from collections import defaultdict

import pytest

from common.io.json import canonical
from experiments.paper.protocols import execution_tasks, make_plan


@pytest.mark.parametrize("profile,arms", [("confidence_boundary", 16), ("closure_comparison", 2)])
def test_each_small_study_pairs_treatments_with_one_of_100_independent_initializations(profile, arms):
    tasks = execution_tasks(profile)
    grouped = defaultdict(list)
    for task in tasks:
        grouped[task.coordinates.replicate].append(task)
    assert len(grouped) == 100
    roots = []
    for group in grouped.values():
        assert len(group) == arms
        assert len({canonical(task.metadata.RNG) for task in group}) == 1
        roots.append(canonical(group[0].metadata.RNG))
    assert len(set(roots)) == 100
    assert make_plan(profile).protocol.rng == "ehk-paired-initialization-pcg-v1"
    assert tasks[0].metadata.RNG != execution_tasks(profile, seed_namespace="independent-rerun")[0].metadata.RNG


@pytest.mark.parametrize("primary,local,count", [
    ("confidence_boundary", "confidence_boundary_kh0_local", 300),
    ("closure_comparison", "closure_comparison_kh0", 200),
])
def test_no_history_checks_share_primary_initialization_seeds_and_have_distinct_run_ids(primary, local, count):
    reference = {task.coordinates.replicate: task.metadata.RNG for task in execution_tasks(primary)}
    tasks = execution_tasks(local)
    assert len(tasks) == count
    assert all(task.metadata.PostRetainCount == 0 for task in tasks)
    assert all(task.metadata.RNG == reference[task.coordinates.replicate] for task in tasks)
    assert not {task.id for task in tasks} & {task.id for task in execution_tasks(primary)}
    if primary == "confidence_boundary":
        assert {task.metadata.HKParams.Tolerance for task in tasks} == {.35, .45, .55}


def test_unrelated_small_studies_have_independent_initializations():
    assert execution_tasks("confidence_boundary")[0].metadata.RNG != execution_tasks("closure_comparison")[0].metadata.RNG


def test_old_cli_profile_names_are_not_aliases():
    for old_name in ("epsilon", "gradation", "replicate", "mech"):
        with pytest.raises(ValueError, match="unknown task"):
            make_plan(old_name)
